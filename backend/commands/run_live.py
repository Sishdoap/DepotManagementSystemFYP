"""Live truck identification: recordings in, vehicle profiles in the database out.

Follows the hourly files that backend/commands/record_streams.py is writing (no
extra camera connections; backend/cameras/live_source.py), and for every truck that
passes the checkpoint writes one row to `truck_passes` (backend/database/tables.py):
container code(s), size/type, vehicle type, vehicle and trailer plate,
capacity class — first as "provisional" while the truck is in view, then
"final" once it has left and its crops have been read.

    decoder thread per camera ──► main loop ──────────────────► database
      (backend.cameras.live_source)            detect + track (one YOLO, backend.detection.live_tracking)
                                   vehicle type per detection
                                   crops for OCR ─► spool dir
                                   event assembly (backend.detection.live_events)
                                   PassRecorder (backend.records.pass_recorder)
                                        │ final event          ▲ reads
                                        ▼                      │
                                   OCR process (PaddleOCR, backend.text_reading.truck_reads)

PaddleOCR runs in its own process with the footage memory caps (detection
side 1920 px, 6 GB GPU memory; see backend/text_reading/truck_reads.py); YOLO and the type
classifier share one CUDA context in the main process. The OCR process
reads a truck's crops ahead while its event is still assembling and reads
final events first (backend.text_reading.ocr_service.OcrService); --no-prefetch turns reading
ahead off (same results, only later).

With --replay <hour folder> the same pipeline runs over a finished hour
as fast as the machine allows (demo fallback, and how every test hour is run). --replay also takes several hour folders or whole day
folders (`~/depot_recordings/2026-11-14`): each camera's files are played
back to back with continuous time, so trucks crossing an hour boundary
stay one pass and gaps (PC off) stay gaps.
Live, it starts at the beginning of the file being
written now, ~30 s before the present (--from-hour-start: from the
beginning of that file, catching up at ~3.4x real time).

Clock offsets: live recordings are stamped with the PC clock, measured
within 1 s of the camera overlay (13 Nov), so live mode uses zero offsets
unless --offsets-from points at an hour folder with a measured
clock_offsets.yaml. --replay of one hour uses that hour's clock_offsets.yaml
when present and zero offsets otherwise (load_camera_configs); a multi-hour
replay uses zero offsets like live mode (or --offsets-from).

For the web pages (backend/commands/serve_ui.py) it also writes, under
--live-dir: a preview of each camera about once a second with the tracked
boxes, a thumbnail per camera of every finished truck, the pictures its codes
and plates were read from (backend.records.evidence), and a status file.
`--replay <hour> --speed 1` plays a recorded hour at real-time pace — the
demo fallback when the streams are down.

With --rtsp the pipeline reads the camera streams directly
(backend.cameras.live_source.StreamFollower, URLs from .env — the login is never
printed): no recorder and nothing written to disk except crops, previews
and the database. Added after recording stopped (2026-11-17, the disk WSL
lives on hung under 24/7 recording). Times are the PC clock at connection
plus stream timestamps, so offsets are zero as in file-following live mode.

The database file (default depot_passes.db) holds plates and stays out of git.

Usage:
    python -m backend.commands.run_live                                   # live, following the recorder
    python -m backend.commands.run_live --rtsp                            # live, straight from the streams
    python -m backend.commands.run_live --replay ~/depot_recordings/2026-11-13/1100 \
        --db sqlite:///results/recordings/2026-11-13_1100/live_replay.db
    python -m backend.commands.run_live --replay ~/depot_recordings/2026-11-14 \
        --db sqlite:///results/arrivals/2026-11-14.db --live-dir results/arrivals/live
"""

import argparse
import dataclasses
import multiprocessing as mp
import queue
import signal
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from backend.detection.tracks import TrackWriter, in_entry_lane_now
from backend.cameras.camera_config import at_frame_rate, load_camera_configs
from backend.cameras.frame_rate import BASE_SAMPLE_EVERY, parse_camera_rates
from backend.container_codes.voting import CODE_FUSERS, DEFAULT_CODE_FUSER

root_dir = Path(__file__).resolve().parents[2]

DONE = object()


def ocr_worker(jobs, results, roles, frames_per_camera, det_max_side, gpu_mem_mb, use_gpu,
               plate_mode="ocr", plate_weights=None, plate_card=None, plate_cameras=None,
               keep_crops=None, save_reads=None):
    """OCR process: read ahead while trucks assemble (PrefetchJob), read each final
    event (OcrJob, always first), send the reads back (backend.text_reading.ocr_service.OcrService).
    With plate_mode detector/both the plate detector runs here too."""
    # Ctrl-C / SIGTERM reach the whole process group; the main process ends
    # this one by sending None after the last job.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    from backend.text_reading.ocr_service import OcrService
    from backend.text_reading.text_reader import PaddleTextReader
    from backend.text_reading.crops import keep_job_crops
    from backend.text_reading.truck_reads import save_code_reads
    from backend.records.pass_recorder import PrefetchJob
    reader = PaddleTextReader(use_gpu=use_gpu, det_max_side=det_max_side, gpu_mem_mb=gpu_mem_mb)
    detector = None
    if plate_mode != "ocr":
        from backend.plates.plate_detector import UltralyticsPlateDetector
        detector = UltralyticsPlateDetector(plate_weights, plate_card)
    svc = OcrService(reader, roles, max_frames_per_camera=frames_per_camera,
                     plate_detector=detector, plate_mode=plate_mode, plate_cameras=plate_cameras)
    results.put(("ready", None, None))
    while True:
        try:                                          # wait only when there is nothing to do
            job = jobs.get() if svc.idle else jobs.get_nowait()
        except queue.Empty:
            job = False
        if job is None:
            break
        if job is not False:
            if isinstance(job, PrefetchJob):
                svc.add_prefetch(job.pass_uid, job.crops)
            else:
                svc.add_final(job)
            continue                                  # take everything queued before working
        t0 = time.time()
        done = svc.step()
        if done is None:
            continue                                  # one crop read ahead
        job, reads, err = done
        if keep_crops:                                # before the reads go back: the main
            keep_job_crops(job.pass_uid, job.crops, keep_crops)   # process then deletes the crops
        if save_reads and err is None:
            save_code_reads(job.pass_uid, reads, save_reads)
        results.put((job.pass_uid, reads, err or f"{time.time() - t0:.0f} s"))


def decode(follower, q, stop):
    try:
        for sf in follower.frames():
            while not stop.is_set():
                try:
                    q.put(sf, timeout=0.5)
                    break
                except queue.Full:
                    continue
            if stop.is_set():
                break
    finally:
        q.put(DONE)


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(Path.home() / "depot_recordings"),
                        help="Recorder output folder (live mode).")
    parser.add_argument("--replay", nargs="+", default=None,
                        help="Replay finished recordings instead: one hour folder, or several "
                             "hour/day folders played back to back.")
    parser.add_argument("--rtsp", action="store_true",
                        help="Live straight from the camera streams in --env (no recorder needed).")
    parser.add_argument("--env", default=str(root_dir / ".env"),
                        help="File with RTSP_CAM_<n>=rtsp://... lines (--rtsp).")
    parser.add_argument("--connect-wait-s", type=float, default=60.0,
                        help="--rtsp: go on without cameras that have not connected by then.")
    parser.add_argument("--config", default="config/cameras.yaml")
    parser.add_argument("--offsets-from", default=None,
                        help="Hour folder whose clock_offsets.yaml to use in live mode.")
    parser.add_argument("--db", default="sqlite:///depot_passes.db",
                        help="Not depot_live.db: the gate simulator wipes that file on start.")
    parser.add_argument("--live-dir", default="frames/live",
                        help="Camera previews, pass thumbnails and status for the web pages.")
    parser.add_argument("--preview-every-s", type=float, default=1.0)
    parser.add_argument("--speed", type=float, default=0.0,
                        help="Replay: play at this multiple of real time (1 = as live, for the "
                             "demo); 0 = as fast as possible.")
    parser.add_argument("--spool", default=str(Path.home() / "depot_live_spool"))
    parser.add_argument("--model", default="models/yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--sample-every", type=int, default=5, help="Every Nth frame (20 fps / 5 = 4 fps).")
    parser.add_argument("--camera-sample-every", nargs="+", default=None, metavar="CAM=N",
                        help="Every Nth frame on single cameras, e.g. 561=2 (10 fps). Rules that count "
                             "frames keep their meaning in seconds (backend/cameras/frame_rate.py).")
    parser.add_argument("--frames-per-camera", type=int, default=60,
                        help="OCR frame budget per camera per truck; 0 = all.")
    parser.add_argument("--det-max-side", type=int, default=1920)
    parser.add_argument("--gpu-mem-mb", type=int, default=6144)
    parser.add_argument("--cpu-ocr", action="store_true")
    parser.add_argument("--update-every-s", type=float, default=5.0)
    parser.add_argument("--status-every-s", type=float, default=60.0)
    parser.add_argument("--from-hour-start", action="store_true",
                        help="Live: read the current hour from its start (default: from ~30 s ago).")
    parser.add_argument("--make-weights", default="models/truck_make.pt",
                        help="Truck make model (camera 561); skipped with a notice if missing.")
    parser.add_argument("--make-card", default="models/truck_make_card.json")
    parser.add_argument("--no-make", action="store_true", help="Do not predict truck make.")
    parser.add_argument("--plate-mode", choices=("ocr", "detector", "both"), default="ocr",
                        help="Plates from OCR text of the whole crop (baseline), from the trained "
                             "plate detector, or both (backend.text_reading.truck_reads.read_crop).")
    parser.add_argument("--plate-cameras", nargs="+", default=None,
                        help="Read plates only on these cameras (default: every plate camera, "
                             "roles cab/side/codes); container codes are not affected.")
    parser.add_argument("--plate-weights", default="models/plate_detector.pt")
    parser.add_argument("--plate-card", default="models/plate_detector_card.json")
    parser.add_argument("--no-prefetch", action="store_true",
                        help="Start OCR only once a truck's event is final (as before 2026-11-20).")
    parser.add_argument("--keep-crops", default=None,
                        help="Keep each final pass's crops (+ crops.json) under this folder for "
                             "reading again later (backend/evaluation/reread_test_passes.py); results unchanged.")
    parser.add_argument("--save-code-reads", default=None,
                        help="Keep every truck's per-frame code readings here (DIR/<pass>.json).")
    parser.add_argument("--code-fuser", choices=tuple(CODE_FUSERS), default=DEFAULT_CODE_FUSER,
                        help="How a second container is found: split-pass = approach and departure "
                             "voted separately (default); whole-pass = the rule of the 24-26 Dec "
                             "final test (backend.container_codes.voting).")
    parser.add_argument("--save-tracks", default=None,
                        help="Also write every tracked box to this CSV, to check event rules "
                             "without decoding again.")
    parser.add_argument("--max-minutes", type=float, default=None,
                        help="Replay: stop after this many minutes of video (testing).")
    return parser


def main():
    args = build_parser().parse_args()

    import cv2
    from backend.records.page_files import (write_camera_preview, write_pass_evidence,
                                            write_pass_thumbnail, write_status)
    from backend.database.tables import init_schema, make_engine
    from backend.database.passes import list_passes
    from backend.detection.live_events import LiveEventAssembler
    from backend.records.pass_recorder import PassRecorder
    from backend.cameras.live_source import (CameraFollower, FrameMerger, StreamFollower,
                                             camera_files, replay_files)
    from backend.cameras.recording import load_stream_urls
    from backend.detection.live_tracking import (CropSpool, MultiCameraTracker,
                                                 UltralyticsDetector, frame_makes, frame_types,
                                                 type_crops)
    from backend.vehicles.truck_make import UltralyticsTruckMakeClassifier
    from backend.vehicles.vehicle_type import UltralyticsVehicleTypeClassifier

    replay = args.replay is not None
    if replay:
        folders = [Path(r).expanduser() for r in args.replay]
        files = replay_files(folders)
        if not files:
            sys.exit(f"No recordings under {', '.join(map(str, folders))}")
        if len(folders) == 1 and all(len(fs) == 1 for fs in files.values()):   # one hour
            hour = folders[0]
            configs = load_camera_configs(args.config, videos_dir=hour)
        else:
            hour = folders[0] if len(folders) == 1 else Path(f"{folders[0]} +{len(folders) - 1}")
            configs = load_camera_configs(args.config, videos_dir=args.offsets_from)
            if not args.offsets_from:
                configs = {c: dataclasses.replace(cfg, clock_offsets=((0.0, 0.0),))
                           for c, cfg in configs.items()}
        first = min((fs[0] for fs in files.values()), key=lambda p: p.name.split("_", 1)[1])
        last = max((fs[-1] for fs in files.values()), key=lambda p: p.name.split("_", 1)[1])
        print(f"{sum(map(len, files.values()))} files, {first.name} .. {last.name}", flush=True)
    else:
        configs = load_camera_configs(args.config, videos_dir=args.offsets_from)
        if not args.offsets_from:
            configs = {c: dataclasses.replace(cfg, clock_offsets=((0.0, 0.0),))
                       for c, cfg in configs.items()}
        files = {}
    urls = {}
    if args.rtsp and not replay:
        urls = load_stream_urls(args.env)             # {port: url}; never printed
        if not urls:
            sys.exit(f"No RTSP_CAM_ lines in {args.env}")
    cameras = [c for c, cfg in configs.items() if cfg.role != "ignore"
               and (not replay or c in files) and (not urls or c in urls)]
    try:
        every = parse_camera_rates(args.camera_sample_every, cameras, args.sample_every)
    except ValueError as e:
        sys.exit(f"--camera-sample-every: {e}")
    configs = {c: at_frame_rate(cfg, every[c]) if c in every else cfg for c, cfg in configs.items()}
    other_rate = {c: n for c, n in every.items() if n != BASE_SAMPLE_EVERY}
    roles = {c: configs[c].role for c in configs}
    source = ("Replaying " + str(hour) if replay
              else "Live from the camera streams" if urls else "Live from " + args.root)
    print(f"{source}: cameras {', '.join(cameras)}", flush=True)
    print("Frames per second: " + ", ".join(f"{c} {20 / every[c]:g}" for c in cameras), flush=True)

    engine = make_engine(args.db)
    init_schema(engine)
    spool = CropSpool(Path(args.spool).expanduser() / datetime.now().strftime("%Y%m%d-%H%M%S"), roles)

    ctx = mp.get_context("spawn")
    jobs, results = ctx.Queue(), ctx.Queue()
    ocr = ctx.Process(target=ocr_worker, daemon=True, args=(
        jobs, results, roles, args.frames_per_camera or None, args.det_max_side or None,
        args.gpu_mem_mb or None, not args.cpu_ocr, args.plate_mode, args.plate_weights,
        args.plate_card, args.plate_cameras, args.keep_crops, args.save_code_reads))
    ocr.start()
    kind, _, _ = results.get()                        # wait for PaddleOCR before taking the GPU
    assert kind == "ready"
    print(f"Plates: {args.plate_mode}" + (f" ({args.plate_weights})" if args.plate_mode != "ocr" else "")
          + (f" on cameras {', '.join(args.plate_cameras)} only" if args.plate_cameras else ""), flush=True)

    track_writer = TrackWriter(args.save_tracks) if args.save_tracks else None
    tracker = MultiCameraTracker(UltralyticsDetector(args.model, args.imgsz, args.conf),
                                 sample_every=other_rate)
    classifier = UltralyticsVehicleTypeClassifier()
    make_model = None
    if not args.no_make:
        if Path(args.make_weights).exists() and Path(args.make_card).exists():
            make_model = UltralyticsTruckMakeClassifier(args.make_weights, args.make_card)
            print(f"Truck make: {', '.join(make_model.classes)} on camera 561 "
                  f"(T={make_model.temperature:g}, unknown < {make_model.unknown_threshold:g})", flush=True)
        else:
            print(f"Truck make: no model at {args.make_weights} — make left empty", flush=True)
    live_dir = Path(args.live_dir)

    def save_thumbnail(uid, crop):
        img = cv2.imread(crop.path)
        if img is not None:
            write_pass_thumbnail(uid, crop.camera, img, live_dir=live_dir)

    def save_evidence(uid, items):
        try:
            write_pass_evidence(uid, items, live_dir=live_dir)
        except (OSError, ValueError, cv2.error) as e:  # a picture must not cost the truck's result
            print(f"  no evidence pictures for {uid}: {type(e).__name__}", flush=True)

    recorder = PassRecorder(engine, jobs.put, source="replay" if replay else "live",
                            thumbnail=save_thumbnail, make_model=make_model,
                            prefetch=not args.no_prefetch,
                            light_max_height={c: k.light_max_height_px for c, k in configs.items()
                                              if k.light_max_height_px is not None},
                            sample_every=other_rate, evidence=save_evidence, discard=spool.remove,
                            code_fuser=CODE_FUSERS[args.code_fuser]())

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    followers, queues, threads = {}, {}, []
    for cam in cameras:
        if urls:
            f = StreamFollower(cam, urls[cam], sample_every=every[cam])
            followers[cam], queues[cam] = f, queue.Queue(maxsize=4)
            th = threading.Thread(target=decode, args=(f, queues[cam], stop), daemon=True)
            th.start()
            threads.append(th)
            continue
        skip = 0.0
        if not replay and not args.from_hour_start:
            current = camera_files(args.root, cam)
            if current:
                skip = max(0.0, (datetime.now() - current[-1][0].started_at).total_seconds() - 30)
        f = CameraFollower(args.root, cam, live=not replay, sample_every=every[cam],
                           files=files[cam] if replay else None, skip_s=skip)
        followers[cam], queues[cam] = f, queue.Queue(maxsize=4)
        th = threading.Thread(target=decode, args=(f, queues[cam], stop), daemon=True)
        th.start()
        threads.append(th)

    # The assembler needs each camera's reference recording, known once its follower has opened it.
    assembler = None
    merger = FrameMerger(queues, DONE, wait_for_all=replay)
    latest_t: dict[str, float] = {}
    frames_done, ocr_done, t_start = Counter(), 0, time.time()
    next_update = next_status = next_heartbeat = 0.0
    next_preview: dict[str, float] = {}
    pace_start = None                                 # (wall, video t) when pacing a replay
    pending_frames: dict[str, list] = {c: [] for c in cameras}

    def handle_results(block=False):
        nonlocal ocr_done
        while True:
            try:
                uid, reads, info = results.get(timeout=1.0 if block else 0.0)
            except queue.Empty:
                return
            p = recorder.on_reads(uid, reads)
            ocr_done += 1
            print(f"  final {p.entry_time:%H:%M:%S} {' '.join(p.codes) or '-':24} "
                  f"{p.size_type or '-':5} {p.vehicle_type:17} {p.capacity_class:7} "
                  f"{p.make or '-':16} "
                  f"plates {'yes' if p.plate else '-'}/{'yes' if p.trailer_plate else '-'} "
                  f"({reads.frames_read} frames, {reads.from_cache} read ahead, {info})", flush=True)
            if not block:
                continue
            return

    while not merger.finished and not stop.is_set():
        batch = []
        for sf in merger.next_batch():
            if args.max_minutes and sf.t > args.max_minutes * 60:
                followers[sf.camera].stop()
                continue
            batch.append(sf)
        for cam, f in followers.items():
            if assembler is not None:
                assembler.set_stalled(cam, f.stalled)
        if not batch:
            handle_results()
            continue
        if replay and args.speed > 0:
            t_video = min(sf.t for sf in batch)
            if pace_start is None:
                pace_start = (time.time(), t_video)
            ahead = (t_video - pace_start[1]) / args.speed - (time.time() - pace_start[0])
            if ahead > 0:
                time.sleep(min(ahead, 1.0))
        if (assembler is None and urls and time.time() - t_start > args.connect_wait_s
                and not all(followers[c].reference for c in cameras)):
            # a camera that never connected must not hold up the others
            dead = [c for c in cameras if not followers[c].reference]
            print(f"No stream from camera(s) {', '.join(dead)} after {args.connect_wait_s:.0f} s "
                  f"({', '.join(sorted({followers[c].last_error or '?' for c in dead}))}); "
                  f"going on without them", flush=True)
            for c in dead:
                followers[c].stop()
                merger.drop(c)
                pending_frames.pop(c, None)
            cameras = [c for c in cameras if c not in dead]
        if assembler is None and cameras and all(followers[c].reference for c in cameras):
            # only the cameras actually followed: a dropped camera has no reference recording
            assembler = LiveEventAssembler({c: configs[c] for c in cameras},
                                           {c: followers[c].reference for c in cameras})
        out = tracker.step(batch)
        if track_writer is not None:
            for sf in batch:
                track_writer.write(sf.camera, out.get(sf.camera, []))
        for sf in batch:
            dets = out.get(sf.camera, [])
            latest_t[sf.camera] = sf.t
            frames_done[sf.camera] += 1
            if roles[sf.camera] != "ignore" and dets:
                keep, crops = type_crops(sf.image, dets)
                recorder.add_types(sf.camera, frame_types(classifier, sf.camera, keep, crops))
                if make_model is not None:
                    recorder.add_makes(sf.camera, frame_makes(
                        make_model, sf.camera, keep, crops,
                        frame_size=(sf.image.shape[1], sf.image.shape[0])))
                for d in dets:
                    c = spool.save(sf.camera, d, sf.image)
                    if c is not None:
                        recorder.add_crop(c)
            if time.time() >= next_preview.get(sf.camera, 0.0):
                next_preview[sf.camera] = time.time() + args.preview_every_s
                wall = assembler.wall(sf.camera, sf.t) if assembler else None
                write_camera_preview(sf.camera, sf.image,
                                     [(*d.box, f"#{d.track_id}") for d in dets
                                      if in_entry_lane_now(d, configs[sf.camera])],
                                     live_dir=live_dir,
                                     label=f"{sf.camera}  {wall:%H:%M:%S}" if wall else sf.camera)
            if assembler is None:
                pending_frames[sf.camera].append((sf.t, dets))
            else:
                for t, ds in pending_frames.pop(sf.camera, []):
                    assembler.add_frame(sf.camera, t, ds)
                assembler.add_frame(sf.camera, sf.t, dets)
        if assembler is not None:
            now = assembler.now()
            if now is not None and now.timestamp() >= next_update:
                next_update = now.timestamp() + args.update_every_s
                recorder.on_update(assembler.update())
                spool.remove(recorder.drop_crops_before(latest_t, keep_s=900))
        handle_results()
        if time.time() >= next_heartbeat:
            next_heartbeat = time.time() + 2.0
            now = assembler.now() if assembler else None
            write_status({"mode": "replay" if replay else "live",
                          "source": str(hour) if replay else "camera streams" if urls else args.root,
                          "video_time": now.isoformat() if now else None,
                          "lag_s": (datetime.now() - now).total_seconds() if now and not replay else None,
                          "speed": args.speed if replay else 1.0,
                          "stalled": sorted(c for c, f in followers.items() if f.stalled),
                          "ocr_pending": len(recorder.pending), "ocr_done": ocr_done,
                          "updated": time.time()}, live_dir=live_dir)
        if time.time() >= next_status:
            next_status = time.time() + args.status_every_s
            now = assembler.now() if assembler else None
            lag = f", {(datetime.now() - now).total_seconds():.0f} s behind" if now and not replay else ""
            print(f"[{datetime.now():%H:%M:%S}] video {now:%H:%M:%S}{lag}; " if now else
                  f"[{datetime.now():%H:%M:%S}] starting; ", end="")
            print(f"frames {dict(frames_done)}; OCR pending {len(recorder.pending)}, "
                  f"done {ocr_done}", flush=True)

    stop.set()
    if track_writer is not None:
        track_writer.close()
    for f in followers.values():
        f.stop()
    if replay and assembler is not None:
        recorder.on_update(assembler.update(final_all=True))
        print(f"Video done in {time.time() - t_start:.0f} s; waiting for OCR of "
              f"{len(recorder.pending)} trucks", flush=True)
        while recorder.pending:
            handle_results(block=True)
    jobs.put(None)
    ocr.join(timeout=60)
    final = list_passes(engine, status="final", limit=10000)
    print(f"Done in {time.time() - t_start:.0f} s: {len(final)} final passes in {args.db}")


if __name__ == "__main__":
    main()

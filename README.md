# Depot Traffic Management System

Final Year Project, University of Malaya
Author: Muhammad Aiman Bin Sharuddin (23063615)
Supervisor: Dr. Liew Wei Shung
Collaborator: Innonics Sdn. Bhd.

The system watches the entrance of a container depot through its existing CCTV
cameras. For every truck that enters, it reads the container codes and number
plates, recognises the type and make of the vehicle, and saves one combined
record. A routing algorithm then decides which inspection gate each truck should
go to. Everything is shown on a web page that runs on the local machine.

Identification runs on real camera footage, live or recorded. Gate routing is
tested in simulation, including on the arrival times of real trucks.

## How it works

```
5 cameras → find and track vehicles → type, make, text reading → combine all frames
          → one record per truck → database → web interface
                                            → gate routing (simulated)
```

| Subsystem | What it uses | Notes |
|---|---|---|
| Vehicle detection and tracking | YOLOv8n (pretrained) + ByteTrack | 4 frames per second from each camera; entry rules ignore trucks that are leaving |
| Container codes, size/type and plates | PaddleOCR, PP-OCRv5 (pretrained) | Codes are checked with the ISO 6346 check digit and marked verified, recovered or inferred |
| Combining readings | Voting across frames and cameras | Front and rear containers are voted on separately |
| Vehicle type | YOLO11s classifier, trained on public and collaborator pictures | Reported as truck or light vehicle |
| Truck make | YOLO11s classifier, trained on depot footage | Scania, Volvo, Hino, other, or not visible |
| Plate detector (optional) | YOLO26n, trained on depot and public Malaysian plates | Finds plates well but did not improve reading, so it is off by default |
| Gate routing | Unstrict FIFO v2 | Keeps arrival order, but may hold a truck briefly for a faster gate |
| Database | SQLite through SQLAlchemy Core | One record per truck visit |
| Web interface | HTML, CSS and JavaScript, Python standard library server | Overview, live cameras, truck records, visit search and gates |
| Live video | MediaMTX (separate program) | Passes the camera streams to the browser; optional |

## Results

Tested on labelled footage from one depot, with 95% confidence intervals in
brackets.

- **All sessions** is every labelled session from November and December 2026, run
  with the latest version. Some of this footage was also used during development,
  so these figures may be slightly optimistic.
- **Unseen footage** is the final test: 213 vehicles over three days
  (24–26 December, daytime). The version was frozen before the footage was viewed
  and scored once.

| Measure | All sessions | Unseen footage |
|---|---|---|
| Vehicles found | 257/259 = 99% (97–100) | 211/213 = 99% |
| False entries | 22/279 = 8% (5–12) | 14/225 = 6% |
| **Container codes, every code on the truck right** | **188/240 = 78% (73–83)** | **101/146 = 69% (61–76)** |
| – trucks with one container | 143/175 = 82% (75–87) | 84/104 = 81% |
| – trucks with two containers | 45/65 = 69% (57–79) | 17/42 = 40% |
| Codes, including inferred check digits | 195/240 = 81% (76–86) | 102/146 = 70% |
| Container size/type | 147/158 = 93% (88–96) | 124/134 = 93% |
| Vehicle plate | 223/254 = 88% (83–91) | 184/211 = 87% |
| Trailer plate | 119/192 = 62% (55–69) | 101/164 = 62% |
| Truck or light vehicle | 251/259 = 97% (94–98) | 205/213 = 96% |
| Truck make (December only) | 189/201 = 94% (90–97) | 189/201 = 94% |
| Record complete | 228/259 = 88% (84–91) | 186/213 = 87% |
| Record complete and correct | 178/259 = 69% (63–74) | 127/213 = 60% |
| Truck found by searching its numbers | 234/244 = 96% (93–98) | 194/202 = 96% |

Combining frames is what makes this work. In the final test, a single frame from
one camera read the full code on only 3–12% of trucks, against 69% with all frames
and cameras together. The improved two-container rule was added after that test and
is included only in the "All sessions" column.

### Gate routing (simulated)

Change in average total time (waiting plus inspection) compared with strict FIFO:

| Scenario | Unstrict FIFO v2 |
|---|---|
| Real arrivals, gates of 3, 5 and 7 minutes: 17 Nov / 22–23 Dec / 24–26 Dec | −15.1% / −30.0% / −24.4% |
| Real arrivals, three equal 5-minute gates | No change |
| Stress test at 1.5 trucks per minute, gates of 180, 90 and 30 seconds | −26.4% |
| Same stress test at 2.4 trucks per minute | −6.4% (not significant) |

The target was a cut of more than 25%, which is met only in some of these
settings. The time saved comes from using faster gates more, not from shorter
queues, so there is no benefit when all gates are equally fast.

### Limitations

- All footage is from one depot. The unseen test is daytime only, and code reading
  is less accurate in the evening and at night.
- Trucks carrying two containers and trailer plates are the weakest areas.
- Few light vehicles were seen, and always answering "truck" would already score
  about 95%. Tankers and box trucks could not be tested at the depot.
- Labels were prepared with help from an AI tool and checked by one person.
- Gate speeds are assumptions, and routing has not been tried at the depot itself.

## Getting started

Developed on Ubuntu (WSL2) with Python 3.12 and an NVIDIA GPU.

```bash
git clone https://github.com/Sishdoap/DepotManagementSystemFYP.git
cd DepotManagementSystemFYP
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -r requirements-ultralytics.txt
pytest tests/
```

For OCR on the GPU, follow the steps at the top of `requirements-gpu.txt`. The
trained models, footage, photographs and camera logins are not in this repository.

**Identify trucks and open the web interface** (two terminals):

```bash
python -m backend.commands.run_live --replay <recorded hour folder> --speed 1   # or --rtsp for live cameras
python -m backend.commands.serve_ui                                             # http://127.0.0.1:8510
```

`--rtsp` reads the camera links from `.env`. Plates are masked unless `serve_ui`
is started with `--show-plates`. For live video on the Cameras page, see
`backend/commands/serve_live_video.py`.

**Evaluate the routing algorithms** (about 4 minutes):

```bash
python -m backend.evaluation.run_evaluation     # 5 routers, 5 arrival rates, 30 seeds
python -m backend.evaluation.plot_evaluation    # plots and tables in results/plots/
```

## Repository layout

| Folder | Contents |
|---|---|
| `frontend/` | Web pages, styles and browser code |
| `backend/cameras/` | Camera streams, recordings, live video |
| `backend/detection/` | Finding and tracking vehicles, entry rules |
| `backend/text_reading/` | Reading text in truck pictures, shared by codes and plates |
| `backend/container_codes/` | ISO 6346 checks, correction and voting |
| `backend/plates/` | Number plates, the plate detector and its training |
| `backend/vehicles/` | Vehicle type and truck make |
| `backend/records/` | One record per truck, its pictures, visit search |
| `backend/routing/` | Unstrict FIFO, comparison routers, gate simulation |
| `backend/database/` | Tables and queries |
| `backend/api/` | Web server behind the pages |
| `backend/evaluation/` | Programs behind the results above |
| `backend/commands/` | Programs to start: live run, interface, recorder, gate replay |
| `tests/` | Automated tests (631), in the same folders |
| `config/` | Camera roles and the frozen test settings |
| `results/` | Created when the evaluation runs; not stored in the repository |

Code that was only used in FYP1 was removed in January 2027. It is still available
under the tag `final-rc`.

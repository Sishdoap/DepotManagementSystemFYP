"""Made-up truck passes shared by several test files."""

from datetime import datetime, timedelta

from backend.records.profiles import VehicleProfile

T0 = datetime(2026, 12, 10, 10, 0, 0)


def profile(uid, minutes, codes=("TGCU5320032",), code_status="verified", plate="BQB7404",
            vehicle_type="container_carrier", notes=("plate: also read BQB7401", "code: 2nd read")):
    t = T0 + timedelta(minutes=minutes)
    return VehicleProfile(uid, t, t + timedelta(seconds=40), ("561", "557"), codes=codes,
                          code_status=code_status, code_support=7, size_type="45G1",
                          vehicle_type=vehicle_type, vehicle_type_conf=0.876,
                          plate=plate, plate_support=3, capacity_class="heavy",
                          notes=list(notes))

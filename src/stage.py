import json
import os
import threading
import time

import stage_link
import stage_math
import stage_store


VOLTAGE_REGISTER = 0x0178
CONTROLWORD = 0x0380
STATUSWORD = 0x0381
MODE = 0x03C2
MODE_DISPLAY = 0x03C3
POSITION = 0x03C8
TARGET = 0x03E7
PROFILE_VELOCITY = 0x03F8
PROFILE_ACCEL = 0x03FC
PROFILE_DECEL = 0x03FE
QUICK_STOP_DECEL = 0x0400
PROFILE_POSITION_MODE = 1
FACTORY_MODE = 3
HOMING_MODE = 6
HOMING_METHOD = 0x0416
HOMING_SWITCH_SPEED = 0x0417
HOMING_ZERO_SPEED = 0x0419
HOMING_ACCEL = 0x041B
NEGATIVE_LIMIT_HOMING = 17
POSITIVE_LIMIT_HOMING = 18
HOMING_SPEED_MM_S = 2.0
HOMING_TIMEOUT_SECONDS = 120
LIMIT_MARGIN_MM = 1.0
MIN_TRAVEL_MM = 30.0
MAX_TRAVEL_MM = 85.0
# 608Fh reads 131072 counts per turn, gear 1:1, lead screw 1 mm.
UNITS_PER_MM = 131072
ACCEL_MM_S2 = 4.0
STOP_DECEL_MM_S2 = 20.0
HOLD_TIMEOUT_SECONDS = 0.8
ARRIVE_TOLERANCE_UNITS = 1311
MIN_MOVE_UNITS = 13
SLAVE_X = 1
SLAVE_Y = 2
SETTLE_SECONDS = 0.3
MOTION_BLOCKED = (
    "Рух столу вимкнений на цьому комп'ютері. "
    "Див. docs/stage/README.md"
)


class StageError(Exception):
    pass


class Stage:
    def __init__(self, link):
        self.link = link
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._busy = False
        self._note = ""
        self._voltage = None
        self._voltage_at = 0.0
        self._hold = None
        self._hold_deadline = 0.0

    @property
    def simulated(self):
        return self.link is None

    @property
    def motion_enabled(self):
        if self.simulated:
            return True
        return os.environ.get("TILLETIA_STAGE_MOTION") == "1"

    def status(self):
        state = stage_store.get_state()
        voltage = self._voltage_cached()
        machine = None
        axes = None
        if not self.simulated:
            try:
                state = self._forget_if_restarted(state)
                machine = self._machine_position(state)
                axes = {
                    axis: self._axis_state(slave)
                    for axis, slave in self._axis_slaves(state).items()
                }
            except (OSError, stage_link.ModbusError):
                pass
        if machine is None:
            source = "simulated" if self.simulated else "commanded"
            machine = state["machine_mm"]
        else:
            source = "encoder"
        with self._lock:
            busy = self._busy
            note = self._note
        return {
            "connected": self.link is not None and voltage is not None,
            "simulated": self.simulated,
            "motion_enabled": self.motion_enabled,
            "busy": busy,
            "note": note,
            "voltage_v": voltage,
            "position_mm": self._user_position(state, machine),
            "position_source": source,
            "axes": axes,
            "axes_config": state["axes"],
            "speed_mm_s": state["speed_mm_s"],
            "step_mm": state["step_mm"],
            "workspace_mm": self._workspace(state),
            "limits_found": state["limits_mm"] is not None,
            "zero_set": state["zero_set"],
            "points": state["points"],
            "routes": stage_store.list_routes(),
        }

    def update_settings(self, speed_mm_s=None, step_mm=None, workspace_mm=None, axes=None):
        fields = {}
        if axes is not None:
            current = stage_store.get_state()["axes"]
            for name in ("swap_xy", "invert_x", "invert_y"):
                if name in axes and bool(axes[name]) != current[name]:
                    fields[name] = 1 if axes[name] else 0
            if fields:
                fields["zero_set"] = 0
                with self._lock:
                    self._note = "Осі змінено, поставте нуль заново"
        if speed_mm_s is not None:
            fields["speed_mm_s"] = stage_math.clean_speed(speed_mm_s)
        if step_mm is not None:
            step = float(step_mm)
            if step <= 0 or step > 5:
                raise ValueError("Крок від 0 до 5 мм")
            fields["step_mm"] = round(step, 4)
        if workspace_mm is not None:
            box = {
                "min_x": float(workspace_mm["min_x"]),
                "max_x": float(workspace_mm["max_x"]),
                "min_y": float(workspace_mm["min_y"]),
                "max_y": float(workspace_mm["max_y"]),
            }
            if box["min_x"] >= box["max_x"] or box["min_y"] >= box["max_y"]:
                raise ValueError("Робоче вікно порожнє")
            fields.update(box)
        if fields:
            stage_store.update_state(**fields)
        return self.status()

    def jog(self, axis, sign, step_mm=None):
        if axis not in ("x", "y"):
            raise ValueError("Вісь x або y")
        sign = 1 if int(sign) >= 0 else -1
        state = stage_store.get_state()
        step = state["step_mm"] if step_mm is None else float(step_mm)
        if step <= 0 or step > 5:
            raise ValueError("Крок від 0 до 5 мм")
        state = self._require_motion(state)
        user = self._user_position(state, self._machine_position(state))
        target = {"x": user["x"], "y": user["y"]}
        target[axis] = round(user[axis] + step * sign, 4)
        return self._move_now(state, target)

    def move_to(self, x_mm, y_mm):
        state = self._require_motion(stage_store.get_state())
        target = stage_math.clean_points([{"x": x_mm, "y": y_mm}])[0]
        return self._move_now(state, target)

    def _move_now(self, state, target):
        self._require_inside(target, self._workspace(state))
        self._claim("Стіл уже їде")
        try:
            self._prepare_axes(state["speed_mm_s"])
            self._go_to(state, target, state["speed_mm_s"])
            with self._lock:
                self._note = ""
        finally:
            self._release_axes()
            with self._lock:
                self._busy = False
        return self.status()

    def hold(self, axis, sign):
        if axis not in ("x", "y"):
            raise ValueError("Вісь x або y")
        sign = 1 if int(sign) >= 0 else -1
        with self._lock:
            if self._busy and self._hold == (axis, sign):
                self._hold_deadline = time.time() + HOLD_TIMEOUT_SECONDS
                return {"holding": True}
        state = self._require_motion(stage_store.get_state())
        user = self._user_position(state, self._machine_position(state))
        edge = self._workspace(state)[("max_" if sign > 0 else "min_") + axis]
        if (edge - user[axis]) * sign < 0.01:
            raise StageError("Стіл уже біля межі робочого вікна")
        target = {"x": user["x"], "y": user["y"]}
        target[axis] = edge
        self._claim("Стіл уже їде")
        with self._lock:
            self._hold = (axis, sign)
            self._hold_deadline = time.time() + HOLD_TIMEOUT_SECONDS
            self._note = ""
        threading.Thread(target=self._hold_worker, args=(state, user, target, axis), daemon=True).start()
        return self.status()

    def release_hold(self):
        with self._lock:
            self._hold_deadline = 0.0
        return self.status()

    def _hold_released(self):
        with self._lock:
            return self._stop.is_set() or time.time() > self._hold_deadline

    def _hold_worker(self, state, user, target, axis):
        speed = state["speed_mm_s"]
        try:
            if self.simulated:
                started = time.time()
                distance = abs(target[axis] - user[axis])
                direction = 1 if target[axis] > user[axis] else -1
                travelled = 0.0
                while travelled < distance and not self._hold_released():
                    time.sleep(0.05)
                    travelled = min(speed * (time.time() - started), distance)
                    point = {"x": user["x"], "y": user["y"]}
                    point[axis] = round(user[axis] + direction * travelled, 4)
                    self._go_to(state, point, speed)
                return
            slave = self._axis_slaves(state)[axis]
            zero = state["zero_mm"] if state["zero_set"] else {"x": 0.0, "y": 0.0}
            goal = self._axis_signs(state)[axis] * round((target[axis] + zero[axis]) * UNITS_PER_MM)
            self._prepare_axes(speed, slaves=(slave,))
            if self._hold_released():
                return
            self._write32(slave, TARGET, goal - self._read_position_units(slave))
            self.link.write_registers(slave, CONTROLWORD, [0x5F])
            time.sleep(0.1)
            self.link.write_registers(slave, CONTROLWORD, [0x4F])
            while not self._hold_released():
                time.sleep(0.05)
                status = self.link.read_holding(slave, STATUSWORD, 1)[0]
                if status & 0x08:
                    raise StageError("Аварія осі %d (стан 0x%04X)" % (slave, status))
                if status & 0x0400 and abs(self._read_position_units(slave) - goal) <= ARRIVE_TOLERANCE_UNITS:
                    with self._lock:
                        self._note = "Межа робочого вікна"
                    break
        except Exception as exc:
            with self._lock:
                self._note = str(exc)
        finally:
            self._release_axes()
            with self._lock:
                self._hold = None
                self._busy = False

    def stop(self):
        self._stop.set()
        self._release_axes()
        with self._lock:
            self._note = "Зупинено"
        return self.status()

    def set_zero(self):
        with self._lock:
            if self._busy:
                raise StageError("Спочатку зупиніть маршрут")
        state = stage_store.get_state()
        machine = self._machine_position(state)
        self._mark_session()
        stage_store.update_state(
            machine_x=machine["x"],
            machine_y=machine["y"],
            zero_x=machine["x"],
            zero_y=machine["y"],
            zero_set=1,
        )
        with self._lock:
            self._note = "Нуль поставлено в поточному кадрі"
        return self.status()

    def add_point(self, point=None):
        state = stage_store.get_state()
        if point is None:
            current = self._user_position(state, self._machine_position(state))
        else:
            current = stage_math.clean_points([point])[0]
        points = state["points"] + [current]
        stage_math.clean_points(points)
        stage_store.update_state(points_json=json.dumps(points))
        return self.status()

    def pop_point(self):
        state = stage_store.get_state()
        stage_store.update_state(points_json=json.dumps(state["points"][:-1]))
        return self.status()

    def replace_points(self, points):
        cleaned = stage_math.clean_points(points)
        stage_store.update_state(points_json=json.dumps(cleaned))
        return self.status()

    def fill_goryaev(self, step_mm, width_mm=3.0, height_mm=3.0, second_offset=None):
        points = stage_math.serpentine(width_mm, height_mm, float(step_mm))
        if second_offset is not None:
            dx = float(second_offset["x"])
            dy = float(second_offset["y"])
            points = points + [
                {"x": round(point["x"] + dx, 4), "y": round(point["y"] + dy, 4)}
                for point in points
            ]
            stage_math.clean_points(points)
        stage_store.update_state(points_json=json.dumps(points))
        with self._lock:
            self._note = "Сітку записано: %d точок" % len(points)
        return self.status()

    def save_route(self, name):
        name = (name or "").strip()
        if not name or len(name) > 80:
            raise ValueError("Дайте маршруту назву до 80 символів")
        state = stage_store.get_state()
        if not state["points"]:
            raise ValueError("Немає точок для збереження")
        stage_store.save_route(name, state["points"], state["speed_mm_s"])
        with self._lock:
            self._note = "Маршрут «%s» збережено" % name
        return self.status()

    def load_route(self, route_id):
        route = stage_store.get_route(route_id)
        if route is None:
            raise StageError("Маршрут не знайдено")
        stage_store.update_state(
            points_json=json.dumps(route["points"]),
            speed_mm_s=route["speed_mm_s"],
        )
        return self.status()

    def delete_route(self, route_id):
        if not stage_store.delete_route(route_id):
            raise StageError("Маршрут не знайдено")
        return self.status()

    def run_points(self, points=None, speed_mm_s=None):
        state = stage_store.get_state()
        points = state["points"] if points is None else stage_math.clean_points(points)
        if not points:
            raise ValueError("Маршрут порожній")
        speed = state["speed_mm_s"] if speed_mm_s is None else stage_math.clean_speed(speed_mm_s)
        state = self._require_motion(state)
        for point in points:
            self._require_inside(point, self._workspace(state))
        self._claim("Стіл уже їде")
        with self._lock:
            self._note = "Їде маршрут"
        threading.Thread(
            target=self._run_worker,
            args=(points, speed),
            daemon=True,
        ).start()
        return self.status()

    def _run_worker(self, points, speed):
        try:
            self._prepare_axes(speed)
            for point in points:
                if self._stop.is_set():
                    break
                state = self._require_motion(stage_store.get_state())
                self._require_inside(point, self._workspace(state))
                self._go_to(state, point, speed)
                if self._stop.wait(SETTLE_SECONDS):
                    break
            with self._lock:
                if self._stop.is_set():
                    self._note = "Маршрут зупинено"
                else:
                    self._note = "Маршрут пройдено"
        except Exception as exc:
            with self._lock:
                self._note = str(exc)
        finally:
            self._release_axes()
            with self._lock:
                self._busy = False

    def find_limits(self):
        if self.simulated:
            raise StageError("Стіл не підключений до цього комп'ютера")
        if not self.motion_enabled:
            raise StageError(MOTION_BLOCKED)
        self._claim("Стіл уже їде")
        with self._lock:
            self._note = "Шукаю межі ходу"
        threading.Thread(target=self._limits_worker, daemon=True).start()
        return self.status()

    def _limits_worker(self):
        try:
            stage_store.update_state(limits_set=0, zero_set=0)
            limits = {slave: self._find_axis_limits(slave) for slave in (SLAVE_X, SLAVE_Y)}
            stage_store.update_state(
                limit_min_1=limits[1][0],
                limit_max_1=limits[1][1],
                limit_min_2=limits[2][0],
                limit_max_2=limits[2][1],
                limits_set=1,
                zero_set=0,
            )
            self._prepare_axes(HOMING_SPEED_MM_S)
            for slave, (low, high) in limits.items():
                start = self._read_position_units(slave)
                self._move_axis(slave, start, round((low + high) / 2 * UNITS_PER_MM) - start, HOMING_SPEED_MM_S)
            with self._lock:
                self._note = "Межі знайдено: вісь %d — %.1f мм, вісь %d — %.1f мм" % (
                    SLAVE_X, limits[SLAVE_X][1] - limits[SLAVE_X][0],
                    SLAVE_Y, limits[SLAVE_Y][1] - limits[SLAVE_Y][0],
                )
        except Exception as exc:
            with self._lock:
                self._note = str(exc)
        finally:
            self._release_axes()
            with self._lock:
                self._busy = False

    def _find_axis_limits(self, slave):
        self.link.write_registers(slave, MODE, [HOMING_MODE])
        time.sleep(0.05)
        if self.link.read_holding(slave, MODE_DISPLAY, 1)[0] != HOMING_MODE:
            raise StageError("Вісь %d не перейшла в режим пошуку нуля" % slave)
        self._write32(slave, HOMING_SWITCH_SPEED, round(HOMING_SPEED_MM_S * UNITS_PER_MM))
        self._write32(slave, HOMING_ZERO_SPEED, round(HOMING_SPEED_MM_S / 10 * UNITS_PER_MM))
        self._write32(slave, HOMING_ACCEL, round(ACCEL_MM_S2 * UNITS_PER_MM))
        for word in (6, 7, 0x0F):
            self.link.write_registers(slave, CONTROLWORD, [word])
            time.sleep(0.15)
        status = self.link.read_holding(slave, STATUSWORD, 1)[0]
        if status & 0x6F != 0x27:
            raise StageError("Вісь %d не ввімкнулась (стан 0x%04X)" % (slave, status))
        self._home(slave, NEGATIVE_LIMIT_HOMING)
        travel = self._home(slave, POSITIVE_LIMIT_HOMING) / UNITS_PER_MM
        self.link.write_registers(slave, CONTROLWORD, [6])
        if not MIN_TRAVEL_MM <= travel <= MAX_TRAVEL_MM:
            raise StageError("Вісь %d: незвичний хід %.1f мм" % (slave, travel))
        return (round(-travel, 4), 0.0)

    def _home(self, slave, method):
        self.link.write_registers(slave, CONTROLWORD, [0x0F])
        self.link.write_registers(slave, HOMING_METHOD, [method])
        time.sleep(0.05)
        self.link.write_registers(slave, CONTROLWORD, [0x1F])
        deadline = time.time() + HOMING_TIMEOUT_SECONDS
        last = self._read_position_units(slave)
        settled = 0
        time.sleep(0.3)
        while True:
            if self._stop.is_set():
                raise StageError("Зупинено")
            time.sleep(0.1)
            status = self.link.read_holding(slave, STATUSWORD, 1)[0]
            position = self._read_position_units(slave)
            if status & 0x08:
                raise StageError("Аварія осі %d (стан 0x%04X)" % (slave, status))
            if status & 0x2000:
                raise StageError("Вісь %d не знайшла кінцевик" % slave)
            if status & 0x1000 and status & 0x0400 and abs(position) <= ARRIVE_TOLERANCE_UNITS * 10:
                settled += 1
                if settled >= 2:
                    return last
                continue
            settled = 0
            if abs(position) > UNITS_PER_MM:
                last = position
            if time.time() > deadline:
                raise StageError("Вісь %d не дійшла до кінцевика" % slave)

    def _claim(self, busy_message):
        with self._lock:
            if self._busy:
                raise StageError(busy_message)
            self._stop.clear()
            self._busy = True

    def _go_to(self, state, user_target, speed):
        zero = state["zero_mm"] if state["zero_set"] else {"x": 0.0, "y": 0.0}
        if self.simulated:
            stage_store.update_state(
                machine_x=round(user_target["x"] + zero["x"], 4),
                machine_y=round(user_target["y"] + zero["y"], 4),
            )
            return
        signs = self._axis_signs(state)
        for axis, slave in self._axis_slaves(state).items():
            if self._stop.is_set():
                raise StageError("Зупинено")
            start = self._read_position_units(slave)
            target = signs[axis] * round((user_target[axis] + zero[axis]) * UNITS_PER_MM)
            if abs(target - start) > MIN_MOVE_UNITS:
                self._move_axis(slave, start, target - start, speed)

    def _prepare_axes(self, speed, slaves=(SLAVE_X, SLAVE_Y)):
        if self.simulated:
            return
        velocity = round(speed * UNITS_PER_MM)
        accel = round(ACCEL_MM_S2 * UNITS_PER_MM)
        for slave in slaves:
            self.link.write_registers(slave, MODE, [PROFILE_POSITION_MODE])
            time.sleep(0.05)
            if self.link.read_holding(slave, MODE_DISPLAY, 1)[0] != PROFILE_POSITION_MODE:
                raise StageError("Вісь %d не перейшла в режим позиціювання" % slave)
            self._write32(slave, PROFILE_VELOCITY, velocity)
            self._write32(slave, PROFILE_ACCEL, accel)
            self._write32(slave, PROFILE_DECEL, accel)
            self._write32(slave, QUICK_STOP_DECEL, round(STOP_DECEL_MM_S2 * UNITS_PER_MM))
            for word in (6, 7, 0x4F):
                self.link.write_registers(slave, CONTROLWORD, [word])
                time.sleep(0.15)
            status = self.link.read_holding(slave, STATUSWORD, 1)[0]
            if status & 0x6F != 0x27:
                raise StageError("Вісь %d не ввімкнулась (стан 0x%04X)" % (slave, status))

    def _move_axis(self, slave, start, delta, speed):
        self._write32(slave, TARGET, delta)
        self.link.write_registers(slave, CONTROLWORD, [0x5F])
        time.sleep(0.1)
        self.link.write_registers(slave, CONTROLWORD, [0x4F])
        expected = start + delta
        seconds = abs(delta) / UNITS_PER_MM / speed + speed / ACCEL_MM_S2 * 2 + 3
        deadline = time.time() + seconds
        while True:
            if self._stop.is_set():
                raise StageError("Зупинено")
            time.sleep(0.05)
            status = self.link.read_holding(slave, STATUSWORD, 1)[0]
            if status & 0x08:
                raise StageError("Аварія осі %d (стан 0x%04X)" % (slave, status))
            position = self._read_position_units(slave)
            if status & 0x0400 and abs(position - expected) <= ARRIVE_TOLERANCE_UNITS:
                return
            if time.time() > deadline:
                raise StageError("Вісь %d не дійшла до точки" % slave)

    def _release_axes(self):
        if self.simulated:
            return
        for word, pause in ((2, stage_math.MAX_SPEED_MM_S / STOP_DECEL_MM_S2 + 0.05), (0, 0.05)):
            for slave in (SLAVE_X, SLAVE_Y):
                try:
                    self.link.write_registers(slave, CONTROLWORD, [word])
                except (OSError, stage_link.ModbusError):
                    pass
            time.sleep(pause)

    def _write32(self, slave, address, value):
        value &= 0xFFFFFFFF
        self.link.write_registers(slave, address, [value >> 16, value & 0xFFFF])

    def _read_position_units(self, slave):
        high, low = self.link.read_holding(slave, POSITION, 2)
        value = (high << 16) | low
        return value - 0x100000000 if value >= 0x80000000 else value

    def _machine_position(self, state):
        if self.simulated:
            return state["machine_mm"]
        signs = self._axis_signs(state)
        return {
            axis: round(signs[axis] * self._read_position_units(slave) / UNITS_PER_MM, 4)
            for axis, slave in self._axis_slaves(state).items()
        }

    def _axis_slaves(self, state):
        if state["axes"]["swap_xy"]:
            return {"x": SLAVE_Y, "y": SLAVE_X}
        return {"x": SLAVE_X, "y": SLAVE_Y}

    def _axis_signs(self, state):
        return {
            "x": -1 if state["axes"]["invert_x"] else 1,
            "y": -1 if state["axes"]["invert_y"] else 1,
        }

    def _axis_state(self, slave):
        status = self.link.read_holding(slave, STATUSWORD, 1)[0]
        return {
            "slave": slave,
            "status_word": status,
            "enabled": status & 0x6F == 0x27,
            "fault": bool(status & 0x08),
        }

    def _require_motion(self, state):
        if not self.motion_enabled:
            raise StageError(MOTION_BLOCKED)
        state = self._forget_if_restarted(state)
        if not self.simulated and not state["zero_set"] and state["limits_mm"] is None:
            raise StageError("Спочатку поставте нуль у кадрі або знайдіть межі")
        return state

    def _forget_if_restarted(self, state):
        if self.simulated or (state["limits_mm"] is None and not state["zero_set"]):
            return state
        for slave in (SLAVE_X, SLAVE_Y):
            if self.link.read_holding(slave, MODE_DISPLAY, 1)[0] == FACTORY_MODE:
                with self._lock:
                    self._note = "Стіл перезапускали: межі й нуль скинуто, знайдіть межі заново"
                return stage_store.update_state(limits_set=0, zero_set=0)
        return state

    def _mark_session(self):
        if self.simulated:
            return
        for slave in (SLAVE_X, SLAVE_Y):
            self.link.write_registers(slave, MODE, [PROFILE_POSITION_MODE])

    def _workspace(self, state):
        limits = state["limits_mm"]
        if limits is None or self.simulated:
            return state["workspace_mm"]
        zero = state["zero_mm"] if state["zero_set"] else {"x": 0.0, "y": 0.0}
        signs = self._axis_signs(state)
        box = {}
        for axis, slave in self._axis_slaves(state).items():
            low, high = limits[slave]
            ends = (signs[axis] * (low + LIMIT_MARGIN_MM), signs[axis] * (high - LIMIT_MARGIN_MM))
            box["min_" + axis] = round(min(ends) - zero[axis], 4)
            box["max_" + axis] = round(max(ends) - zero[axis], 4)
        return box

    def _require_inside(self, point, workspace):
        if not stage_math.inside_workspace(point["x"], point["y"], workspace):
            raise StageError("Точка поза робочим вікном столу")

    def _user_position(self, state, machine):
        if not state["zero_set"]:
            return {"x": machine["x"], "y": machine["y"]}
        return {
            "x": round(machine["x"] - state["zero_mm"]["x"], 4),
            "y": round(machine["y"] - state["zero_mm"]["y"], 4),
        }

    def _voltage_cached(self):
        if self.link is None:
            return None
        now = time.time()
        if self._voltage is not None and now - self._voltage_at < 2:
            return self._voltage
        try:
            raw_x = self.link.read_holding(SLAVE_X, VOLTAGE_REGISTER, 1)[0]
            raw_y = self.link.read_holding(SLAVE_Y, VOLTAGE_REGISTER, 1)[0]
        except (OSError, stage_link.ModbusError):
            self._voltage = None
            return None
        self._voltage = {"x": raw_x / 10.0, "y": raw_y / 10.0}
        self._voltage_at = now
        return self._voltage


_stage = None
_stage_lock = threading.Lock()


def get_stage():
    global _stage
    with _stage_lock:
        if _stage is None:
            port = os.environ.get("TILLETIA_STAGE_PORT", "/dev/ttyUSB0")
            link = None
            if os.path.exists(port):
                link = stage_link.ModbusRtu(port)
            _stage = Stage(link)
        return _stage

"""Efficient textured Earth renderer with an honest optional OpenCL path."""

from functools import lru_cache
from pathlib import Path
import time

import cv2
import numpy as np

from geography import AIRPORTS, CITIES, COUNTRY_BOUNDARIES, ROUTES
from app_paths import resource_root
from solar import solar_subpoint
from weather import weather_description


ROOT = resource_root()
# 512 samples retain enough detail for a 720p sphere while reducing each
# per-frame remap by 36% compared with a 640-square working grid.
GRID_SIZE = 512
MAX_GRID_SIZE = 1024
VIEW_LONGITUDE_OFFSET = 1.55


class Earth:
    """CPU renderer with optional OpenCL texture remapping."""

    def __init__(self, texture_path=None):
        legacy_path = ROOT / "assets" / "earth.jpg"
        high_resolution_path = ROOT / "assets" / "earth_8k.jpg"
        path = Path(texture_path) if texture_path else (
            high_resolution_path if high_resolution_path.is_file() else legacy_path
        )
        self.texture = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if self.texture is None:
            raise RuntimeError(f"Could not load Earth texture: {path}")
        # Keep the 8K source asset, but use a 4K working map: it exceeds the
        # sphere's per-frame sample count without streaming 100 MB each frame.
        source_height, source_width = self.texture.shape[:2]
        render_width = min(source_width, 4096)
        render_height = min(source_height, 2048)
        self.render_texture = cv2.resize(
            self.texture, (render_width, render_height),
            interpolation=cv2.INTER_AREA,
        )
        cloud_path = path.parent / "earth_clouds_8192.png"
        if not cloud_path.is_file():
            cloud_path = path.parent / "earth_clouds_1024.png"
        self.cloud_alpha, self.cloud_source = self._load_cloud_texture(
            cloud_path, source_height, source_width
        )
        self.cloud_working = cv2.resize(
            self.cloud_alpha, (render_width, render_height),
            interpolation=cv2.INTER_AREA,
        )
        self.texture_source = str(path)
        self.country_boundaries = COUNTRY_BOUNDARIES
        self.country_mask = self._make_country_mask(render_height, render_width)
        self.surface_overlays = np.dstack((self.country_mask, self.cloud_working))

        self.solar_latitude, self.solar_longitude = solar_subpoint()
        self.light = self._geo_vector(self.solar_latitude, self.solar_longitude)
        self.mask, self.normals, self.rim = self._sphere_grid(GRID_SIZE)
        self.city_markers = CITIES
        self.airports = AIRPORTS
        self.routes = ROUTES
        self.highlight_route = None
        self.show_cities = True
        self.show_routes = True
        self.show_country_borders = True
        self.show_weather = False
        self.show_atmosphere = True
        self.show_clouds = True
        self.show_space = False
        self.gpu = False
        self.renderer_status = "CPU"
        self._gpu_failed = False
        self._gpu_benchmark_pending = True
        self._ocl_texture = None
        self._stars_cache = {}
        self._solar_updated_at = time.perf_counter()
        self._cloud_epoch = time.perf_counter()
        self.weather_data = {}
        self.weather_status = "Weather is off (press W to load)"
        self.selected_city = CITIES[0]
        self._route_samples = {
            route: self._lift_route(self._great_circle(
                self._geo_vector(AIRPORTS[route.origin].latitude,
                                 AIRPORTS[route.origin].longitude),
                self._geo_vector(AIRPORTS[route.destination].latitude,
                                 AIRPORTS[route.destination].longitude),
            ))
            for route in self.routes
        }

    @staticmethod
    @lru_cache(maxsize=5)
    def _sphere_grid(grid_size):
        """Return cached sphere samples at a resolution suited to globe size."""
        axis = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
        x, y = np.meshgrid(axis, axis)
        radius_squared = x * x + y * y
        mask = (radius_squared <= 1).astype(np.float32)
        z = np.sqrt(np.maximum(0, 1 - radius_squared))
        normals = np.stack((x, -y, z), axis=-1)
        rim = ((1 - z) ** 3)[..., None]
        return mask, normals, rim

    @staticmethod
    def _geo_vector(latitude, longitude):
        lat, lon = np.radians((latitude, longitude))
        return np.array((np.cos(lat) * np.sin(lon), np.sin(lat),
                         np.cos(lat) * np.cos(lon)), dtype=np.float32)

    @staticmethod
    def _geo_to_camera(vectors, rotation):
        """Project geographic-space vectors through the inverse globe view.

        ``render`` rotates camera-space sphere normals into geographic space
        with ``normal @ rotation``. Geographic points must therefore use the
        inverse transform to land on the same pixels: ``geo @ rotation.T``.
        """
        return np.asarray(vectors) @ np.asarray(rotation).T

    @staticmethod
    def _view_rotation(yaw, pitch):
        """Build the camera-to-geography rotation used to sample the sphere."""
        view_yaw = yaw + VIEW_LONGITUDE_OFFSET
        vy, vsy = np.cos(view_yaw), np.sin(view_yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        return np.array(((vy, vsy * sp, vsy * cp), (0, cp, -sp),
                         (-vsy, vy * sp, vy * cp)), dtype=np.float32)

    @staticmethod
    def _great_circle(start, end, count=72):
        dot = float(np.clip(np.dot(start, end), -1, 1))
        angle = np.arccos(dot)
        t = np.linspace(0, 1, count, dtype=np.float32)
        if angle < 1e-5:
            points = (1 - t[:, None]) * start + t[:, None] * end
        else:
            points = (np.sin((1 - t) * angle)[:, None] * start
                      + np.sin(t * angle)[:, None] * end) / np.sin(angle)
        return points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-6)

    @staticmethod
    def _lift_route(path):
        lift = 1 + 0.035 * np.sin(np.linspace(0, np.pi, len(path)))[:, None]
        return path * lift

    @property
    def status(self):
        return self.renderer_status

    @staticmethod
    @lru_cache(maxsize=4)
    def _make_cloud_texture(height, width):
        """Build a deterministic, softly warped and seamless cloud map."""
        rng = np.random.default_rng(9173)
        field = np.zeros((height, width), dtype=np.float32)
        for scale, weight in (((7, 14), 0.48), ((14, 28), 0.30),
                              ((28, 56), 0.16), ((56, 112), 0.06)):
            coarse = rng.random(scale, dtype=np.float32)
            tiled = np.concatenate((coarse[:, -1:], coarse, coarse[:, :1]), axis=1)
            layer = cv2.resize(tiled, (width + 2, height),
                               interpolation=cv2.INTER_CUBIC)[:, 1:-1]
            field += layer * weight

        # Warp the cloud banks with two broad fields so they form irregular
        # fronts rather than a field of smooth circular blobs.
        warp_rng = np.random.default_rng(442)

        def periodic_noise(rows, columns):
            coarse = warp_rng.random((rows, columns), dtype=np.float32)
            padded = np.concatenate((coarse[:, -1:], coarse, coarse[:, :1]), axis=1)
            return cv2.resize(padded, (width + 2, height),
                              interpolation=cv2.INTER_CUBIC)[:, 1:-1]

        warp_x = periodic_noise(8, 16)
        warp_y = periodic_noise(8, 16)
        grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32),
                                     np.arange(height, dtype=np.float32))
        warped = cv2.remap(field, grid_x + (warp_x - 0.5) * 110,
                           grid_y + (warp_y - 0.5) * 58, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_WRAP)

        # A narrow smooth threshold makes wisps around larger cloud systems.
        cloud = np.clip((warped - 0.55) / 0.14, 0, 1)
        cloud = cloud * cloud * (3 - 2 * cloud)
        alpha = np.rint(cloud * 132).astype(np.uint8)
        alpha[:, -1] = alpha[:, 0]
        return alpha

    @classmethod
    def _load_cloud_texture(cls, path, height, width):
        """Load the natural grayscale cloud-opacity map or use the fallback."""
        texture = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if texture is None:
            return cls._make_cloud_texture(height, width), "procedural fallback"
        if texture.ndim == 3 and texture.shape[2] == 4:
            alpha = texture[:, :, 3]
        elif texture.ndim == 3:
            alpha = cv2.cvtColor(texture, cv2.COLOR_BGR2GRAY)
        else:
            alpha = texture
        if alpha.shape != (height, width):
            alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_CUBIC)
        alpha = np.clip(alpha, 0, 255).astype(np.uint8)
        alpha[:, -1] = alpha[:, 0]
        return alpha, str(path)

    @staticmethod
    @lru_cache(maxsize=4)
    def _make_country_mask(height, width):
        """Rasterize Natural Earth country rings into an equirectangular mask."""
        mask = np.zeros((height, width), dtype=np.uint8)
        for ring in COUNTRY_BOUNDARIES:
            for (lat0, lon0), (lat1, lon1) in zip(ring, ring[1:]):
                if abs(lon1 - lon0) > 180:
                    continue
                point0 = (round((lon0 + 180) * (width - 1) / 360),
                          round((90 - lat0) * (height - 1) / 180))
                point1 = (round((lon1 + 180) * (width - 1) / 360),
                          round((90 - lat1) * (height - 1) / 180))
                cv2.line(mask, point0, point1, 255, 3, cv2.LINE_AA)
        return mask

    def _remap_geographic_overlays(self, map_x, map_y, cloud_elapsed=0.0):
        """Map each layer independently so only clouds drift over the surface."""
        cloud = None
        borders = None
        texture_width = self.country_mask.shape[1]
        if self.show_clouds:
            # Keep this offset small and precise; an absolute performance
            # counter loses subpixel precision when cast into the map arrays.
            cloud_offset = np.float32((cloud_elapsed * 3.0) % texture_width)
            cloud_x = np.mod(map_x - cloud_offset, texture_width).astype(np.float32)
            cloud = cv2.remap(
                self.cloud_working, cloud_x, map_y, cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_WRAP,
            )
        if self.show_country_borders:
            # Borders share the exact UV coordinates used for Earth texture
            # sampling. Never apply the cloud animation offset to this layer.
            borders = cv2.remap(
                self.country_mask, map_x, map_y, cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_WRAP,
            )
        return cloud, borders

    @staticmethod
    def _terminator_vectors(sun_direction, count=241):
        """Sample the geographic great circle separating day and night."""
        sun = np.array(sun_direction, dtype=np.float32, copy=True)
        sun /= max(float(np.linalg.norm(sun)), 1e-8)
        reference = np.array((0.0, 1.0, 0.0), dtype=np.float32)
        first = np.cross(sun, reference)
        first /= max(float(np.linalg.norm(first)), 1e-8)
        second = np.cross(sun, first)
        angles = np.linspace(0, 2 * np.pi, count, dtype=np.float32)
        return (np.cos(angles)[:, None] * first
                + np.sin(angles)[:, None] * second)

    @classmethod
    def _draw_terminator(cls, frame, rotation, cx, cy, size, sun_direction):
        """Draw only the visible day/night boundary on the globe surface."""
        geographic = cls._terminator_vectors(sun_direction)
        camera = cls._geo_to_camera(geographic, rotation)
        pixels = np.column_stack((cx + camera[:, 0] * size / 2,
                                  cy - camera[:, 1] * size / 2)).round().astype(np.int32)
        paths = []
        current = []
        for point, pixel in zip(camera, pixels):
            if point[2] > 0:
                current.append(pixel)
            elif len(current) > 1:
                paths.append(np.asarray(current, dtype=np.int32))
                current = []
            else:
                current = []
        if len(current) > 1:
            paths.append(np.asarray(current, dtype=np.int32))
        if len(paths) > 1 and camera[0, 2] > 0 and camera[-1, 2] > 0:
            paths[0] = np.vstack((paths[-1], paths[0][1:]))
            paths.pop()
        if paths:
            cv2.polylines(frame, paths, False, (72, 132, 206),
                          max(1, round(size * 0.002)), cv2.LINE_AA)

    def select_city_at(self, x, y):
        """Select the closest visible city marker to a mouse click."""
        view = getattr(self, "_last_view", None)
        if view is None:
            return False
        rotation, cx, cy, radius = view
        nearest = None
        nearest_distance = 20.0
        for city in self.city_markers:
            point = self._geo_to_camera(
                self._geo_vector(city.latitude, city.longitude), rotation
            )
            if point[2] <= 0:
                continue
            screen_x = cx + point[0] * radius
            screen_y = cy - point[1] * radius
            distance = float(np.hypot(screen_x - x, screen_y - y))
            if distance < nearest_distance:
                nearest, nearest_distance = city, distance
        if nearest is None:
            return False
        self.selected_city = nearest
        return True

    @staticmethod
    def _view_angles_for_city(city, current_yaw=0.0, current_pitch=0.0):
        """Solve the renderer's yaw/pitch view so a city faces the camera."""
        geo_x, geo_y, geo_z = Earth._geo_vector(
            city.latitude, city.longitude
        )
        horizontal = float(np.hypot(geo_y, geo_z))
        view_candidates = (
            (float(np.arctan2(-geo_x, horizontal)),
             float(np.arctan2(geo_y, geo_z))),
            (float(np.arctan2(-geo_x, -horizontal)),
             float(np.arctan2(-geo_y, -geo_z))),
        )
        candidates = []
        for view_yaw, pitch in view_candidates:
            if abs(pitch) > 1.35:
                continue
            yaw = view_yaw - VIEW_LONGITUDE_OFFSET
            yaw = current_yaw + ((yaw - current_yaw + np.pi) % (2 * np.pi) - np.pi)
            score = abs(yaw - current_yaw) + abs(pitch - current_pitch)
            candidates.append((score, yaw, pitch))
        if not candidates:
            view_yaw, pitch = min(view_candidates, key=lambda pair: abs(pair[1] - current_pitch))
            yaw = view_yaw - VIEW_LONGITUDE_OFFSET
            yaw = current_yaw + ((yaw - current_yaw + np.pi) % (2 * np.pi) - np.pi)
            pitch = float(np.clip(pitch, -1.35, 1.35))
            return yaw, pitch
        _, yaw, pitch = min(candidates)
        return yaw, pitch

    def fly_to_city(self, city, control, now=None):
        """Select a city and start a smooth, centered close-up flight."""
        self.selected_city = city
        yaw, pitch = self._view_angles_for_city(city, control.yaw, control.pitch)
        control.fly_to(yaw, pitch, center=(0.5, 0.52), diameter=0.62, now=now)
        return yaw, pitch

    def _surface_cpu(self, map_x, map_y, shade, rim):
        surface = cv2.remap(self.render_texture, map_x, map_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_WRAP)
        return np.clip(surface * shade + rim * np.array([72, 36, 12]),
                       0, 255).astype(np.uint8)

    def _surface_opencl(self, map_x, map_y, shade, rim):
        """Run the expensive texture remap and shading on OpenCL UMat."""
        if self._gpu_failed or not cv2.ocl.haveOpenCL():
            return None
        try:
            cv2.ocl.setUseOpenCL(True)
            if not cv2.ocl.useOpenCL():
                return None
            device = cv2.ocl.Device.getDefault()
            # OpenCL also runs on CPU devices; require the GPU device bit so
            # the control panel cannot label a CPU OpenCL implementation GPU.
            if not device.type() & 4:
                return None
            if self._ocl_texture is None:
                self._ocl_texture = cv2.UMat(self.render_texture)
            remapped = cv2.remap(self._ocl_texture, cv2.UMat(map_x), cv2.UMat(map_y),
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            shade = cv2.UMat(np.ascontiguousarray(np.repeat(shade, 3, axis=2)))
            rim_layer = cv2.UMat(np.ascontiguousarray((rim * np.array([72, 36, 12])).astype(np.float32)))
            surface = cv2.add(cv2.multiply(remapped, shade, dtype=cv2.CV_32F), rim_layer)
            result = surface.get()
            self.gpu = True
            self.renderer_status = "OpenCL GPU (mapping + lighting)"
            return np.clip(result, 0, 255).astype(np.uint8)
        except (cv2.error, RuntimeError, TypeError):
            self._gpu_failed = True
            self.gpu = False
            self.renderer_status = "CPU (OpenCL fallback)"
            return None

    def render(self, background, yaw, pitch, center, diameter):
        frame_clock = time.perf_counter()
        if frame_clock - self._solar_updated_at >= 30:
            self.solar_latitude, self.solar_longitude = solar_subpoint()
            self.light = self._geo_vector(self.solar_latitude, self.solar_longitude)
            self._solar_updated_at = frame_clock
        height, width = background.shape[:2]
        size = max(2, round(height * float(diameter)))
        # Keep the working grid close to the displayed sphere; 256-pixel
        # quality steps avoid oversampling small 720p globes.
        grid_size = max(GRID_SIZE, min(MAX_GRID_SIZE, int(size // 256 * 256)))
        mask, normals, rim = self._sphere_grid(grid_size)
        rotation = self._view_rotation(yaw, pitch)
        rotated = normals @ rotation
        texture_height, texture_width = self.render_texture.shape[:2]
        map_x = ((np.arctan2(rotated[..., 0], rotated[..., 2]) / (2 * np.pi) + 0.5)
                 * (texture_width - 1)).astype(np.float32)
        map_y = ((0.5 - np.arcsin(np.clip(rotated[..., 1], -1, 1)) / np.pi)
                 * (texture_height - 1)).astype(np.float32)
        daylight = np.clip(rotated @ self.light, 0, 1)
        shade = (0.075 + 0.925 * np.power(daylight, 0.82))[..., None]

        gpu_started = time.perf_counter()
        surface = self._surface_opencl(map_x, map_y, shade, rim)
        if surface is not None and self._gpu_benchmark_pending:
            gpu_seconds = time.perf_counter() - gpu_started
            cpu_started = time.perf_counter()
            cpu_surface = self._surface_cpu(map_x, map_y, shade, rim)
            cpu_seconds = time.perf_counter() - cpu_started
            self._gpu_benchmark_pending = False
            # OpenCL transfers can outweigh its gains on integrated GPUs. Keep
            # GPU mode only when a real frame benchmark shows a useful win.
            if gpu_seconds > cpu_seconds * 1.10:
                self._gpu_failed = True
                self.gpu = False
                self.renderer_status = "CPU (faster than OpenCL)"
                surface = cpu_surface
        if surface is None:
            self.gpu = False
            self.renderer_status = "CPU"
            surface = self._surface_cpu(map_x, map_y, shade, rim)

        alpha = cv2.resize(mask, (size, size), interpolation=cv2.INTER_LANCZOS4)
        alpha = np.clip(alpha, 0, 1)[..., None]
        globe = cv2.resize(surface, (size, size), interpolation=cv2.INTER_LANCZOS4)

        cloud, borders = self._remap_geographic_overlays(
            map_x, map_y, time.perf_counter() - self._cloud_epoch
        )
        if self.show_clouds:
            cloud = cv2.resize(cloud, (size, size), interpolation=cv2.INTER_LINEAR)
            light_amount = cv2.resize(shade[..., 0], (size, size), interpolation=cv2.INTER_LINEAR)
            cloud_opacity = (cloud.astype(np.float32) / 255.0 * 0.48
                             * (0.22 + 0.78 * light_amount))[..., None]
            cloud_shadow = (cloud.astype(np.float32) / 255.0 * 0.12
                            * light_amount)[..., None]
            globe = np.clip(globe.astype(np.float32) * (1 - cloud_shadow),
                            0, 255).astype(np.uint8)
            cloud_color = np.array((224, 236, 246), dtype=np.float32)
            globe = np.clip(globe * (1 - cloud_opacity)
                            + cloud_color * cloud_opacity, 0, 255).astype(np.uint8)
        if self.show_country_borders:
            borders = cv2.resize(borders, (size, size), interpolation=cv2.INTER_LINEAR)
            border_opacity = (borders.astype(np.float32) / 255.0 * 0.56)[..., None]
            border_color = np.array((165, 182, 198), dtype=np.float32)
            globe = np.clip(globe * (1 - border_opacity)
                            + border_color * border_opacity, 0, 255).astype(np.uint8)
        frame = background.copy()
        cx, cy = round(float(center[0]) * width), round(float(center[1]) * height)
        left, top = cx - size // 2, cy - size // 2

        if self.show_atmosphere:
            self._draw_atmosphere(frame, cx, cy, size)

        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(width, left + size), min(height, top + size)
        if x1 <= x0 or y1 <= y0:
            return frame
        self._last_view = (rotation, cx, cy, size / 2)
        src = np.s_[y0 - top:y1 - top, x0 - left:x1 - left]
        a = alpha[src]
        patch = frame[y0:y1, x0:x1]
        frame[y0:y1, x0:x1] = (globe[src] * a + patch * (1 - a)).astype(np.uint8)

        if self.show_atmosphere:
            cv2.circle(frame, (cx, cy), max(1, size // 2 - 1),
                       (235, 165, 88), max(1, round(size * 0.0018)), cv2.LINE_AA)

        self._draw_terminator(frame, rotation, cx, cy, size, self.light)

        if self.show_routes:
            self._draw_routes(frame, rotation, cx, cy, size)
        if self.show_cities:
            self._draw_cities(frame, rotation, cx, cy, size)
        return frame

    @staticmethod
    def _draw_atmosphere(frame, cx, cy, size):
        radius = max(2, size // 2)
        halo_size = max(2, int(size * 1.14))
        halo = np.zeros((halo_size, halo_size, 3), dtype=np.uint8)
        center = halo_size // 2
        cv2.circle(halo, (center, center), int(radius * 1.065), (255, 150, 72), -1, cv2.LINE_AA)
        halo = cv2.GaussianBlur(halo, (0, 0), max(1.5, size * 0.014))
        x0, y0 = cx - center, cy - center
        x1, y1 = x0 + halo_size, y0 + halo_size
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(frame.shape[1], x1), min(frame.shape[0], y1)
        if sx1 <= sx0 or sy1 <= sy0:
            return
        source = halo[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        dest = frame[sy0:sy1, sx0:sx1]
        frame[sy0:sy1, sx0:sx1] = cv2.addWeighted(dest, 1.0, source, 0.30, 0)

    @staticmethod
    def _project(vectors, rotation, cx, cy, radius):
        points = Earth._geo_to_camera(vectors, rotation)
        xy = np.column_stack((cx + points[:, 0] * radius,
                              cy - points[:, 1] * radius)).round().astype(np.int32)
        return points, xy

    def _draw_cities(self, frame, rotation, cx, cy, size):
        radius = size / 2
        for city in self.city_markers:
            vector = self._geo_vector(city.latitude, city.longitude)
            point = self._geo_to_camera(vector, rotation)
            if point[2] <= 0:
                continue
            x, y = int(cx + point[0] * radius), int(cy - point[1] * radius)
            if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                selected = city == self.selected_city
                weather = self.weather_data.get(city.name) if self.show_weather else None
                is_night = float(np.dot(vector, self.light)) < -0.08
                color = (75, 155, 255) if is_night else (95, 235, 255)
                if is_night:
                    cv2.circle(frame, (x, y), 8 if selected else 6,
                               (46, 104, 238), 1, cv2.LINE_AA)
                if weather:
                    temperature = weather["temperature_c"]
                    color = ((255, 160, 70) if temperature < 5 else
                             (80, 220, 130) if temperature < 25 else (70, 120, 255))
                    cv2.circle(frame, (x, y), 8 if selected else 6,
                               color, 1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 4 if selected else 3,
                           color, -1, cv2.LINE_AA)
                label = f"{city.name} · {city.country}"
                cv2.putText(frame, label, (x + 6, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.38, (232, 242, 255), 1, cv2.LINE_AA)
                if weather:
                    cv2.putText(frame, f"{weather['temperature_c']:.0f} C",
                                (x + 7, y + 13), cv2.FONT_HERSHEY_SIMPLEX,
                                0.34, color, 1, cv2.LINE_AA)
                if selected:
                    detail = f"{city.latitude:.2f}, {city.longitude:.2f}"
                    if weather:
                        detail += f"  {weather['temperature_c']:.1f} C  "
                        detail += weather_description(weather.get("weather_code"))
                    cv2.putText(frame, detail, (x + 6, y + 27),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                                (175, 215, 235), 1, cv2.LINE_AA)

    def _draw_routes(self, frame, rotation, cx, cy, size):
        radius = size / 2
        now = time.perf_counter()
        for index, route in enumerate(self.routes):
            path = self._route_samples[route]
            camera_points, xy = self._project(path, rotation, cx, cy, radius)
            highlighted = route == self.highlight_route
            color = (90, 188, 255) if highlighted else (180, 122, 58)
            thickness = 2 if highlighted else 1
            for i in range(len(path) - 1):
                if camera_points[i, 2] > 0 and camera_points[i + 1, 2] > 0:
                    cv2.line(frame, tuple(xy[i]), tuple(xy[i + 1]), color,
                             thickness, cv2.LINE_AA)
            phase = (now * 0.12 + index / max(1, len(self.routes))) % 1.0
            marker_index = min(len(path) - 1, int(phase * (len(path) - 1)))
            if camera_points[marker_index, 2] > 0:
                marker_color = (100, 220, 255) if highlighted else (220, 220, 80)
                cv2.circle(frame, tuple(xy[marker_index]), 4 if highlighted else 3,
                           marker_color, -1, cv2.LINE_AA)

    def space_background(self, width, height, intensity=1.0):
        """Return a deterministic cached star field for the requested size."""
        key = (int(width), int(height), float(intensity))
        if key not in self._stars_cache:
            image = np.zeros((height, width, 3), dtype=np.uint8)
            image[:] = (int(3 * intensity), int(2 * intensity), int(1 * intensity))
            rng = np.random.default_rng(42)
            # A broad, low-contrast Milky Way haze gives the empty space depth.
            coarse = rng.random((max(8, height // 40), max(8, width // 40)),
                                dtype=np.float32)
            nebula = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
            nebula = cv2.GaussianBlur(nebula, (0, 0), max(1.0, width * 0.018))
            xx, yy = np.meshgrid(np.linspace(0, 1, width, dtype=np.float32),
                                 np.linspace(0, 1, height, dtype=np.float32))
            band_distance = np.abs(yy - (0.76 - 0.36 * xx))
            band = np.exp(-((band_distance / 0.22) ** 2))
            haze = band * (0.25 + 0.75 * nebula) * (48 * intensity)
            image[:, :, 0] = np.clip(image[:, :, 0].astype(np.float32) + haze, 0, 255)
            image[:, :, 1] = np.clip(image[:, :, 1].astype(np.float32) + haze * 0.48, 0, 255)
            image[:, :, 2] = np.clip(image[:, :, 2].astype(np.float32) + haze * 0.32, 0, 255)

            count = max(240, width * height // 420)
            xs = rng.integers(0, width, count)
            ys = rng.integers(0, height, count)
            brightness = rng.integers(70, 256, count).astype(np.float32)
            cool = rng.random(count) < 0.72
            colors = np.column_stack((brightness,
                                      brightness * np.where(cool, 0.91, 0.80),
                                      brightness * np.where(cool, 0.80, 0.98)))
            image[ys, xs] = np.clip(colors, 0, 255).astype(np.uint8)
            for x, y, value in zip(xs[brightness > 235], ys[brightness > 235],
                                   brightness[brightness > 235]):
                cv2.circle(image, (int(x), int(y)), 1,
                           (int(value * 0.62), int(value * 0.52), int(value * 0.38)),
                           -1, cv2.LINE_AA)
            self._stars_cache[key] = image
        return self._stars_cache[key].copy()

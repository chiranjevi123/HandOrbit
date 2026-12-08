"""Offline guided exploration tours for the interactive Earth."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MissionStop:
    city: str
    narration: str
    route: tuple[str, str] | None = None


@dataclass(frozen=True)
class Mission:
    title: str
    description: str
    stops: tuple[MissionStop, ...]


MISSIONS = (
    Mission(
        "Chase the daylight",
        "Watch local time change as the day/night line crosses the globe.",
        (
            MissionStop("New Delhi", "Start in India as the Sun lights South Asia."),
            MissionStop("London", "Cross toward Europe and compare its local clock."),
            MissionStop("New York", "Cross the Atlantic into the western hemisphere."),
            MissionStop("Tokyo", "Finish in the Pacific as the terminator curves away."),
        ),
    ),
    Mission(
        "Across the Atlantic",
        "Follow two real great-circle links from South Asia to North America.",
        (
            MissionStop("Mumbai", "Begin at the western gateway of India."),
            MissionStop("London", "Follow the Mumbai to London route over Eurasia.", ("BOM", "LHR")),
            MissionStop("New York", "Continue across the Atlantic from London.", ("LHR", "JFK")),
        ),
    ),
    Mission(
        "Pacific rim",
        "Explore the connected cities around the western Pacific.",
        (
            MissionStop("Tokyo", "Start on Japan's Pacific coast."),
            MissionStop("Singapore", "Travel south to the equatorial trade hub."),
            MissionStop("Sydney", "Finish in the Southern Hemisphere."),
        ),
    ),
)


class MissionController:
    """Manage mission selection, stop progression, and globe navigation."""

    def __init__(self):
        self.mission_index = 0
        self.stop_index = 0
        self.active = False
        self.completed = False
        self.stopped = False

    @property
    def mission(self):
        return MISSIONS[self.mission_index]

    @property
    def stop(self):
        return self.mission.stops[self.stop_index]

    @property
    def panel_lines(self):
        if self.active:
            return (
                f"MISSION {self.mission_index + 1}/{len(MISSIONS)}  "
                f"STOP {self.stop_index + 1}/{len(self.mission.stops)}",
                self.mission.title,
                f"{self.stop.city}: {self.stop.narration}",
                "N / E Next stop     X End mission",
            )
        if self.completed:
            return (
                "MISSION COMPLETE",
                self.mission.title,
                "Press E for the next tour or 1-3 to replay a tour.",
            )
        if self.stopped:
            return ("MISSION ENDED", "Press E to start a tour or choose 1-3.")
        return (
            "GUIDED EXPLORATION",
            "1 Daylight   2 Atlantic   3 Pacific Rim",
            "Press E to start; N advances each stop; X ends the tour.",
        )

    def start(self, mission_index, renderer, control, now=None):
        if not 0 <= int(mission_index) < len(MISSIONS):
            raise ValueError(f"mission index must be 0..{len(MISSIONS) - 1}")
        self.mission_index = int(mission_index)
        self.stop_index = 0
        self.active = True
        self.completed = False
        self.stopped = False
        self._visit_stop(renderer, control, now)

    def start_next(self, renderer, control, now=None):
        index = (self.mission_index + 1) % len(MISSIONS) if (
            self.completed or self.stopped or self.active
        ) else self.mission_index
        self.start(index, renderer, control, now)

    def activate(self, renderer, control, now=None):
        """Start the next tour, or advance when a tour is already active."""
        if self.active:
            return self.next_stop(renderer, control, now)
        self.start_next(renderer, control, now)
        return True

    def next_stop(self, renderer, control, now=None):
        if not self.active:
            return False
        if self.stop_index + 1 >= len(self.mission.stops):
            self.active = False
            self.completed = True
            renderer.highlight_route = None
            return False
        self.stop_index += 1
        self._visit_stop(renderer, control, now)
        return True

    def stop_mission(self, renderer):
        if self.active:
            self.active = False
            self.completed = False
            self.stopped = True
            renderer.highlight_route = None

    def _visit_stop(self, renderer, control, now):
        stop = self.stop
        city = next((city for city in renderer.city_markers if city.name == stop.city), None)
        if city is None:
            raise ValueError(f"Mission city is not in the city dataset: {stop.city}")
        renderer.show_cities = True
        renderer.selected_city = city
        renderer.highlight_route = None
        if stop.route:
            renderer.show_routes = True
            renderer.highlight_route = next((
                route for route in renderer.routes
                if (route.origin, route.destination) == stop.route
            ), None)
        renderer.fly_to_city(city, control, now=now)

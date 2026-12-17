from hftsim.messages import Trade, TopOfBook


class RecordingFirm:
    """Placeholder firm: records every message it receives.

    Stands in for the arbitrage firm so configs, topologies and delays can be
    exercised before the strategy exists. send() is how the real firm will
    place orders: through the network, never by calling an exchange.
    """

    def __init__(self, simulator, name: str, network, venues: list[str]):
        self.simulator = simulator
        self.name = name
        self.network = network
        self.venues = list(venues)  # venues this firm subscribes to and can trade on
        self.received: list[tuple[float, Trade | TopOfBook]] = []  # (arrival time, msg)

    def receive(self, msg) -> None:
        self.received.append((self.simulator.time, msg))

    def send(self, venue: str, msg) -> None:
        if venue not in self.venues:
            raise ValueError(f"{self.name}: not connected to venue {venue!r}")
        self.network.send(self.name, venue, msg)

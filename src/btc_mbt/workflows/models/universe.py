"""Registered development factors and deployment vintages."""

FACTORS = ("Roll_original", "Roll_log", "CS", "AR", "OHL", "CHL", "CHLO", "OHLC", "EDGE")


VINTAGES = tuple(f"2025-{month:02d}" for month in range(3, 13))

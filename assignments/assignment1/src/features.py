"""Plain-language meaning of the CICFlowMeter columns, used to document the feature audit."""

import re

# Words used to build a readable description from a CICFlowMeter column name.
DIRECTIONS = {"Fwd": "forward direction", "Bwd": "backward direction", "Flow": "both directions"}
STATISTICS = {
    "Max": "largest",
    "Min": "smallest",
    "Mean": "average",
    "Std": "spread of",
    "Total": "total",
}

SINGLE = {
    "Protocol": "transport protocol number",
    "Flow Duration": "time from first to last packet",
    "Total Fwd Packets": "number of packets, forward direction",
    "Total Backward Packets": "number of packets, backward direction",
    "Total Length of Fwd Packets": "payload bytes, forward direction",
    "Total Length of Bwd Packets": "payload bytes, backward direction",
    "Flow Bytes/s": "bytes per second",
    "Flow Packets/s": "packets per second",
    "Fwd Packets/s": "packets per second, forward direction",
    "Bwd Packets/s": "packets per second, backward direction",
    "Fwd Header Length": "header bytes, forward direction",
    "Bwd Header Length": "header bytes, backward direction",
    "Fwd Header Length.1": "second copy of the forward header bytes",
    "Min Packet Length": "smallest packet size in bytes",
    "Max Packet Length": "largest packet size in bytes",
    "Packet Length Mean": "average packet size in bytes",
    "Packet Length Std": "spread of packet size in bytes",
    "Packet Length Variance": "variance of packet size",
    "Average Packet Size": "average packet size as exported by CICFlowMeter",
    "Avg Fwd Segment Size": "average segment size, forward direction",
    "Avg Bwd Segment Size": "average segment size, backward direction",
    "Down/Up Ratio": "backward to forward packet ratio",
    "Init_Win_bytes_forward": "initial TCP window, forward direction",
    "Init_Win_bytes_backward": "initial TCP window, backward direction",
    "act_data_pkt_fwd": "forward packets that carry data",
    "min_seg_size_forward": "smallest header segment, forward direction",
    "Flow ID": "connection identifier",
    "Source IP": "sending host address",
    "Source Port": "sending port",
    "Destination IP": "receiving host address",
    "Destination Port": "receiving port",
    "Timestamp": "capture time",
}


def describe_feature(name: str) -> str:
    """Meaning of one column. Raises KeyError for a column that is not documented."""
    if name in SINGLE:
        return SINGLE[name]
    # Most columns follow a pattern such as '<direction> <quantity> <statistic>'.
    if match := re.fullmatch(r"(Fwd|Bwd) Packet Length (Max|Min|Mean|Std)", name):
        word = {"Max": "largest", "Min": "smallest", "Mean": "average", "Std": "spread of"}[
            match[2]
        ]
        return f"{word} packet size in bytes, {DIRECTIONS[match[1]]}"
    if match := re.fullmatch(r"(Flow|Fwd|Bwd) IAT (Max|Min|Mean|Std|Total)", name):
        words = {
            "Max": "longest gap",
            "Min": "shortest gap",
            "Mean": "average gap",
            "Std": "spread of gaps",
            "Total": "total time",
        }[match[2]]
        return f"{words} between packets, {DIRECTIONS[match[1]]}"
    if match := re.fullmatch(r"(Active|Idle) (Max|Min|Mean|Std)", name):
        statistic = STATISTICS[match[2]].replace(" of", " of the")
        return f"{statistic} {match[1].lower()} period of the flow"
    if match := re.fullmatch(r"(FIN|SYN|RST|PSH|ACK|URG|CWE|ECE) Flag Count", name):
        return f"TCP {match[1]} flag, as counted by CICFlowMeter"
    if match := re.fullmatch(r"(Fwd|Bwd) (PSH|URG) Flags", name):
        return f"TCP {match[2]} flag, {DIRECTIONS[match[1]]}"
    if match := re.fullmatch(r"(Fwd|Bwd) Avg (Bytes/Bulk|Packets/Bulk|Bulk Rate)", name):
        return f"bulk transfer statistic ({match[2]}), {DIRECTIONS[match[1]]}"
    if match := re.fullmatch(r"Subflow (Fwd|Bwd) (Packets|Bytes)", name):
        return f"{match[2].lower()} per subflow, {DIRECTIONS[match[1]]}"
    raise KeyError(name)


def retention_reason(name: str) -> str:
    """Why a retained behaviour feature is useful for detection."""
    # Fails loudly for an unknown column, so every retained feature is documented.
    describe_feature(name)
    if "IAT" in name or name.startswith(("Active", "Idle")) or name == "Flow Duration":
        return "pacing of the flow; separates floods and slow DoS from normal use"
    if name.endswith("/s"):
        return "traffic intensity; floods and scans differ in rate"
    if "Flag" in name or name == "Protocol":
        return "protocol behaviour of the connection"
    if "Header" in name or name == "min_seg_size_forward":
        return "protocol overhead, grows with the exchange"
    if name == "Down/Up Ratio":
        return "balance of requests and replies"
    return "volume and shape of the exchange"

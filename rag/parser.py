"""
parser.py
---------
Reads conversations.csv and returns a flat list of messages.
Each message = { conv_id, msg_index, speaker, text }
"""

import csv
import re
from pathlib import Path

DATA_PATH = Path(__file__).parent.parent / "data" / "conversations.csv"


def parse_csv(path=DATA_PATH):
    """
    Returns:
        conversations : list of lists  — each inner list = messages of one conversation
        all_messages  : flat list of dicts with keys:
                        conv_id, msg_index, global_index, speaker, text
    """
    conversations = []
    all_messages  = []
    global_idx    = 0

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for conv_id, row in enumerate(reader):
            if not row:
                continue
            raw = row[0].strip()
            # Split on "User N:" boundaries
            parts = re.split(r"(User \d+:)", raw)
            messages = []
            i = 1
            while i < len(parts) - 1:
                speaker = parts[i].strip()
                text    = parts[i + 1].strip()
                if text:
                    msg = {
                        "conv_id"      : conv_id,
                        "msg_index"    : len(messages),
                        "global_index" : global_idx,
                        "speaker"      : speaker,
                        "text"         : text,
                    }
                    messages.append(msg)
                    all_messages.append(msg)
                    global_idx += 1
                i += 2
            if messages:
                conversations.append(messages)

    print(f"[parser] {len(conversations)} conversations, {len(all_messages)} total messages")
    return conversations, all_messages


if __name__ == "__main__":
    convs, msgs = parse_csv()
    print("Sample:", msgs[0])
    print("Sample:", msgs[1])
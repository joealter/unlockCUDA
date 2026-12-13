"""Integration fixture for smooth.cu. Exercise numerical failure and recovery."""

import sys, json

s = json.load(sys.stdin)
history = [t for t in s["trials"] if t["width"] == s["width"]]
if len(history) == 1:
    print(s["baseline"].replace("0.25f", "0.5f"))
else:
    assert "expected" in history[-1]["error"]
    print(
        s["baseline"].replace("2.0f*", "2.0*")
        if s["target"] == "vk"
        else s["baseline"].replace("2.0f*", "2.f*")
    )

"""30,000 customers of a bank in Taiwan in 2005, and whether they paid their credit card bill in the next month."""

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
SHA256 = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"
FILE = Path(__file__).parent.parent / "data" / "default.zip"

LATE = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]        # months late in September, August, ... April
PAID = [f"PAY_AMT{n}" for n in range(1, 7)]
PRIVATE = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]                    # known, but not used for decisions


def read(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as archive, archive.open(archive.namelist()[0]) as file:
        table = pd.read_excel(io.BytesIO(file.read()), header=1, engine="calamine")
    return table.rename(columns={"default payment next month": "DEFAULT"})


def load() -> pd.DataFrame:
    """The customers. The first call downloads 5.5 MB."""
    if not FILE.exists():
        FILE.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL) as answer:
            FILE.write_bytes(answer.read())
    content = FILE.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA256:
        sys.exit(f"{FILE} is not the expected file. Delete it and try again.")
    customers = read(content).drop(columns="ID").drop_duplicates().reset_index(drop=True)
    customers["DEFAULT"] = customers.DEFAULT.astype(bool)
    return customers


def features(c: pd.DataFrame) -> pd.DataFrame:
    """Five facts that a customer can understand and check."""
    # The codes -2, -1 and 0 all mean that nothing is overdue.
    late = c[LATE].clip(lower=0)
    return pd.DataFrame({
        "late_now": late.PAY_0,
        "late_before": (late[LATE[1:]] > 0).sum(axis=1),
        "used": (c.BILL_AMT1 / c.LIMIT_BAL).clip(0, 1.5),
        "paid": c[PAID].sum(axis=1) / 6,
        "limit": c.LIMIT_BAL,
    }).astype(float)

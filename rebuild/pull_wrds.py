"""Pull the CRSP monthly fields the rebuild needs. Requires a WRDS account with CRSP access; nothing pulled may be shared.

  python rebuild/pull_wrds.py       writes msf.parquet, msenames.parquet and msf_v2.parquet to $ELASSO_DATA/crsp

The connection reads ~/.pgpass (see WRDS's documentation), so no user name or password appears here.
"""
import os
from pathlib import Path

import pandas as pd
import sqlalchemy as sa

from elasso import config as C

V2 = ("permno, yyyymm, mthret, mthprc, mthcap, primaryexch, sharetype, securitytype, securitysubtype, issuertype, usincflg, mthdelflg")
QUERIES = {
    "msf": "select permno, date, ret, prc, shrout from crsp.msf where date >= '1959-01-01'",       # legacy format, ends 2024-12
    "msenames": "select permno, namedt, nameendt, shrcd, exchcd from crsp.msenames",
    "msf_v2": f"select {V2} from crsp.msf_v2 where mthcaldt between '1959-01-01' and '2025-12-31'",
}


def engine() -> sa.Engine:
    for line in Path(os.path.expanduser("~/.pgpass")).read_text().splitlines():
        host, port, db, user, *_ = line.split(":")
        if "wrds" in host:
            return sa.create_engine(sa.URL.create("postgresql+psycopg2", user, host=host, port=int(port), database=db),
                                    connect_args={"sslmode": "require", "connect_timeout": 60})
    raise SystemExit("no WRDS entry in ~/.pgpass")


if __name__ == "__main__":
    out, eng = C.DATA / "crsp", engine()
    out.mkdir(parents=True, exist_ok=True)
    for name, sql in QUERIES.items():
        df = pd.read_sql(sql, eng)
        df.to_parquet(out / f"{name}.parquet", index=False)
        print(name, len(df), "rows", flush=True)

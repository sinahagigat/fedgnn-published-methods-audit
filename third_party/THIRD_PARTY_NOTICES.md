# Third-party notices

This file lists every file of the repository that follows code written by others, and its license.

`src/fed/fedsageplus.py` follows the FedSage+ implementation of OpenFGL (github.com/xkLi-Allen/OpenFGL,
commit 5483768), which is MIT licensed. Its license is in `OpenFGL_LICENSE.txt`.

`src/fed/fedgcn.py` follows the simulation in the official FedGCN code (github.com/yh-yao/FedGCN,
commit 378438d, `src/utils.py`, `get_in_comm_indexes`), which is MIT licensed. Its license is in
`FedGCN_LICENSE.txt`.

`src/fed/fedgta.py` and `src/fed/fedspray.py` are reimplemented from the papers and checked against the
official repositories (github.com/xkLi-Allen/FedGTA, commit f8f6828; github.com/xbfu/FedSpray, commit
7e3d589). Neither repository has a license, and no code from them is included. The checks in `tools/`
load the official code from a local clone that the user provides.

`src/fed/fedpub.py` is excluded from the MIT license of this repository. It is the FED-PUB port of
fedgnn-amlworld-audit, ported from the official FED-PUB code (github.com/JinheonBaek/FED-PUB), which has
no license. It is kept unchanged only because every run record hashes the Python files in `src/`
(`code_hash`), so removing it would break that check. No run in this repository uses it: no
configuration selects the algorithm `fedpub`, and the FED-PUB row of the main table is read from
`external/fedgnn-amlworld-audit/e1/analysis/output/runs.csv`.

The files in `external/` are copied unchanged from our two earlier repositories, fedgnn-elliptic-audit
and fedgnn-amlworld-audit (code MIT, run records and analysis outputs CC BY 4.0). Their hashes are in
`external/SHA256SUMS`.

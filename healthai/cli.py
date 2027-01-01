"""Command line: healthai prepare | run | report | simulate | profile"""

import argparse

from . import data, experiment
from .profile import profile
from .report import report
from .simulate import simulate


def main(argv=None):
    parser = argparse.ArgumentParser(prog="healthai", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("prepare", help="convert PPG-DaLiA (downloads it if no --source)")
    p.add_argument("--source", help="official zip, or a folder with S1.pkl to S15.pkl")
    p.add_argument("--data", default="data/ppg_dalia")

    p = commands.add_parser("run", help="leave-one-participant-out training; resumes by fold")
    p.add_argument("--data", default="data/ppg_dalia")
    p.add_argument("--out", default="outputs/loso")
    p.add_argument("--models", nargs="+", default=list(experiment.MODELS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--tests", nargs="+", type=int, help="only these held-out participants")

    p = commands.add_parser("report", help="tables, figures and README section from a run")
    p.add_argument("--out", default="outputs/loso")

    p = commands.add_parser("simulate", help="make simulated recordings for a pipeline check")
    p.add_argument("--data", default="data/simulated")
    p.add_argument("--subjects", type=int, default=15)
    p.add_argument("--minutes", type=float, default=20)

    commands.add_parser("profile", help="parameters, MACs and CPU latency of each network")

    args = parser.parse_args(argv)
    if args.command == "prepare":
        data.prepare(args.source or data.download("data/raw"), args.data)
    elif args.command == "run":
        experiment.run(args.data, args.out, args.models, args.seeds, args.epochs, args.tests)
    elif args.command == "report":
        report(args.out)
    elif args.command == "simulate":
        simulate(args.data, args.subjects, args.minutes)
    else:
        print(profile().round(2).to_string(index=False))


if __name__ == "__main__":
    main()

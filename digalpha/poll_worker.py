"""Small scheduled entry point; no numerical stack, LLM, HTML or growing logs."""
import argparse
from pathlib import Path
import sys


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        from .storage import BoundedStore
        from .research_feeds import FEEDS
        from .research_polling import poll_sources
        return poll_sources(BoundedStore(args.store),list(FEEDS))['exit_code']
    except (ValueError,RuntimeError,OSError) as exc:
        if sys.stderr is not None: print('digAlpha collection: '+str(exc)[:500],file=sys.stderr)
        return 2


if __name__=='__main__': raise SystemExit(main())

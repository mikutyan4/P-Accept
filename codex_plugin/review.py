"""Entry point for the P-Accept plugin skill. Uses the same runtime as server.py."""
from p_accept.app.skill import main

if __name__ == "__main__":
    raise SystemExit(main())

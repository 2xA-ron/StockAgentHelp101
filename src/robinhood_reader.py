"""
RobinhoodReader

Read-only wrapper around robin-stocks: authentication, portfolio lookup and
quotes.  Credentials are read from environment variables.

This project is analysis and decision support only.  There is deliberately no
way to place, modify or cancel an order here.
"""

import os
import pickle
from typing import Dict, Any, Optional
import robin_stocks.robinhood as r
from robin_stocks.robinhood.helper import request_get, set_login_state, update_session
from robin_stocks.robinhood.urls import positions_url
from dotenv import load_dotenv

from src.demo_data import is_demo_mode

if not is_demo_mode():
    load_dotenv()  # demo mode is fully self-contained and must never pick up a real .env

DEFAULT_SESSION_PATH = os.path.expanduser("~/.tokens/robinhood.pickle")


class RobinhoodReader:
    """By default this only *resumes* a cached session and never starts a login.

    A fresh login can require a human to approve a device prompt, which must not
    happen inside an API request.  Do the interactive login once with
    ``python -m src.robinhood_reader --login`` (see __main__ below).
    """

    def __init__(self, username: Optional[str] = None, password: Optional[str] = None,
                 interactive: bool = False, session_path: str = DEFAULT_SESSION_PATH):
        self.session_path = session_path
        self.logged_in = False

        from src.demo_data import is_demo_mode
        if is_demo_mode():
            # Demo mode never touches Robinhood: no credentials are read, no cached session is opened,
            # and no login is attempted.  The seeded demo portfolio is used instead.
            self.username = self.password = None
            return

        self.username = username or os.getenv("ROBINHOOD_USERNAME")
        self.password = password or os.getenv("ROBINHOOD_PASSWORD")

        if interactive and self.username and self.password:
            self.login(self.username, self.password)
        else:
            self.resume_session()

    def resume_session(self) -> bool:
        """Reuse the cached token if it is still valid.  Never triggers a login."""
        try:
            with open(self.session_path, "rb") as f:
                saved = pickle.load(f)
            set_login_state(True)
            update_session("Authorization", "{0} {1}".format(saved["token_type"], saved["access_token"]))
            res = request_get(positions_url(), "pagination", {"nonzero": "true"}, jsonify_data=False)
            res.raise_for_status()
            self.logged_in = True
        except Exception:
            set_login_state(False)
            update_session("Authorization", None)
            self.logged_in = False
        return self.logged_in

    def login(self, username: str, password: str) -> Dict[str, Any]:
        """Authenticate with Robinhood (may need a device approval; run interactively)."""
        response = r.login(username, password)
        # robin_stocks doesn't raise on bad credentials -- it returns a dict
        # with no access_token (often an "error" key instead). Treat that as
        # a failed login rather than silently marking ourselves logged in.
        self.logged_in = bool(response) and "access_token" in response
        return response

    def get_portfolio(self) -> Dict[str, Any]:
        """Return current holdings and buying power."""
        if not self.logged_in:
            raise RuntimeError("Not logged in to Robinhood")

        holdings = r.build_holdings()
        profile = r.load_account_profile()

        return {
            "holdings": holdings,
            "buying_power": profile.get("buying_power"),
            "cash": profile.get("cash"),
            "equity": profile.get("equity"),
        }

    def get_quote(self, symbol: str) -> Dict[str, Any]:
        """Get the latest quote for a symbol."""
        return r.get_quotes(symbol)


if __name__ == "__main__":
    import sys

    if "--login" in sys.argv:
        rh = RobinhoodReader(interactive=True)
        print("logged_in:", rh.logged_in)
    else:
        rh = RobinhoodReader()
        if rh.logged_in:
            print(rh.get_portfolio())
        else:
            print("No valid cached session. Run: python -m src.robinhood_reader --login")

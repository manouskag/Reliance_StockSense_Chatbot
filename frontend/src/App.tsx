
import { useEffect, useState } from "react";

import {
  Activity,
  ShieldCheck,
  LogIn,
  LogOut,
} from "lucide-react";

import ChatPanel from "./components/ChatPanel";

import {
  firebaseConfigured,
  watchUser,
} from "./services/firebase";

import {
  loginWithGoogle,
  logoutUser,
} from "./services/auth";

import type { User } from "firebase/auth";

import "./styles.css";

export default function App() {
  // APPLICATION STATE

  const [user, setUser] = useState<User | null>(null);
  const [authMessage, setAuthMessage] = useState("");
  const [authChecking, setAuthChecking] = useState(true);
  const [authActionLoading, setAuthActionLoading] = useState(false);

  // MONITOR FIREBASE AUTHENTICATION

  useEffect(() => {
    const unsubscribe = watchUser((currentUser) => {
      setUser(currentUser);
      setAuthChecking(false);
      setAuthMessage("");
    });

    return unsubscribe;
  }, []);

  // GOOGLE LOGIN

  async function handleGoogleLogin() {
    if (authActionLoading) return;

    try {
      setAuthActionLoading(true);
      setAuthMessage("");

      await loginWithGoogle();
    } catch (error: unknown) {
      console.error("Google login error:", error);

      setAuthMessage(
        error instanceof Error
          ? error.message
          : "Google authentication failed. Please try again."
      );
    } finally {
      setAuthActionLoading(false);
    }
  }

  // USER LOGOUT

  async function handleLogout() {
    if (authActionLoading) return;

    try {
      setAuthActionLoading(true);
      setAuthMessage("");

      await logoutUser();
    } catch (error: unknown) {
      console.error("Logout error:", error);

      setAuthMessage(
        error instanceof Error
          ? error.message
          : "Unable to sign out. Please try again."
      );
    } finally {
      setAuthActionLoading(false);
    }
  }

  return (
    <main className="app-shell">

      {/* HEADER */}

      <header className="topbar">

        <a className="brand" href="#">

          <span className="brand-mark">
            <Activity />
          </span>

          <span>
            Reliance
            <span className="brand-accent">StockSense</span>

            <small>AI MARKET COMPANION</small>
          </span>

        </a>

        <div className="top-actions">

          <span className="market-pill">
            <i />
            NSE · RELIANCE
          </span>

          {user ? (
            <button
              className="outline-btn"
              onClick={() => void handleLogout()}
              disabled={authActionLoading}
            >
              <LogOut size={15} />

              {authActionLoading
                ? "Signing out..."
                : "Sign out"}
            </button>
          ) : (
            <span className="guest-label">
              {authChecking
                ? "Checking account..."
                : "Guest mode"}
            </span>
          )}

        </div>

      </header>

      {/* HERO SECTION */}

      <section className="hero">

        <div className="eyebrow">
          <span />
          INTELLIGENT STOCK ANALYSIS
        </div>

        <h1>
          Make sense of the market.
          <br />
          <em>One question at a time.</em>
        </h1>

        <p>
          Explore Reliance Industries...
        </p>

      </section>

      {/* MAIN CONTENT */}

      <div className="content-grid">

        {/* CHATBOT */}

        <ChatPanel user={user} />

        {/* SIDEBAR */}

        <aside className="side-column">

          {/* ACCOUNT AND HISTORY */}

          <section className="side-card">

            <div className="side-title">

              <ShieldCheck size={18} />

              <h3>Account</h3>

            </div>

            {authChecking ? (

              <p className="muted">
                Checking your authentication status...
              </p>

            ) : user ? (

              <>

                <p className="muted">
                  Signed in as
                </p>

                <div className="user-profile">

                  {user.photoURL ? (
                    <img
                      src={user.photoURL}
                      alt="Google profile"
                      className="profile-image"
                    />
                  ) : null}

                  <div>

                    <b className="email-text">
                      {user.displayName || "Google User"}
                    </b>

                    <p className="muted">
                      {user.email}
                    </p>

                  </div>

                </div>

                <p className="muted">
                  Your new chat messages are saved to your
                  private account.
                </p>

              </>

            ) : (

              <>

                <p className="muted">

                  {firebaseConfigured
                    ? "Sign in with Google to save your chat history across sessions."
                    : "Connect Firebase to enable Google login and cloud chat history. The chatbot works without it."}

                </p>

                {firebaseConfigured && (

                  <div className="auth-form">

                    <button
                      onClick={() => void handleGoogleLogin()}
                      disabled={authActionLoading}
                    >

                      <LogIn size={15} />

                      {authActionLoading
                        ? "Connecting..."
                        : "Continue with Google"}

                    </button>

                  </div>

                )}

              </>

            )}

            {/* AUTHENTICATION ERROR */}

            {authMessage && (

              <small className="error-text">
                {authMessage}
              </small>

            )}

          </section>

          {/* FINANCIAL DISCLAIMER */}

          <section className="disclaimer">

            <b>Risk reminder</b>

            <p>
              Model outputs are experimental estimates based
              on historical data. They can be wrong and are
              not financial advice.
            </p>

          </section>

        </aside>

      </div>

      {/* FOOTER */}

      <footer>

        RELIANCE STOCKSENSE AI

        <span> · </span>

        EDUCATIONAL PROJECT

      </footer>

    </main>
  );
}

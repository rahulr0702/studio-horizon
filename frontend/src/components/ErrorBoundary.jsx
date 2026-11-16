import { Component } from "react";
import { TriangleAlert } from "lucide-react";

export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, info) {
    console.error("ReelIQ UI error", error, info);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="not-found">
          <div className="not-found-card">
            <span className="empty-icon">
              <TriangleAlert size={30} />
            </span>
            <span className="eyebrow">Interface error</span>
            <h1>Something broke in the workspace.</h1>
            <p>
              The backend may still be processing your project. Reload the page
              or return to the dashboard.
            </p>
            <div className="not-found-actions">
              <button
                type="button"
                className="button button--primary"
                onClick={() => window.location.reload()}
              >
                Reload page
              </button>
              {/* Plain link: this boundary sits outside the router. */}
              <a href="/app" className="button button--secondary">
                Dashboard
              </a>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

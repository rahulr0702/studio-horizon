import { Link } from "react-router-dom";
import { ArrowLeft, Compass } from "lucide-react";
import { useDocumentTitle } from "../lib/hooks";

export default function NotFound() {
  useDocumentTitle("Page not found");
  return (
    <div className="not-found">
      <div className="not-found-card">
        <span className="empty-icon">
          <Compass size={30} />
        </span>
        <span className="eyebrow">404</span>
        <h1>This cut does not exist.</h1>
        <p>
          The page you requested is not part of this build. Head back to the
          workspace or the product overview.
        </p>
        <div className="not-found-actions">
          <Link to="/app" className="button button--primary">
            Open dashboard
          </Link>
          <Link to="/" className="button button--secondary">
            <ArrowLeft size={15} /> Back to overview
          </Link>
        </div>
      </div>
    </div>
  );
}

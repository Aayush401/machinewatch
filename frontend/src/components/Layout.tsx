import { NavLink, Outlet } from 'react-router-dom'

import { useBackendReadiness } from '../hooks/useBackendReadiness'
import { useTheme } from '../hooks/useTheme'
import { ColdStartBanner } from './ColdStartBanner'

export function Layout() {
  const { theme, toggleTheme } = useTheme()
  const { phase, retryNow } = useBackendReadiness()

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <header className="site-header">
        <div className="container header-inner">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true">
              MW
            </span>
            <div>
              <span className="brand-title">MachineWatch</span>
              <span className="brand-subtitle">Telemetry Failure Monitor</span>
            </div>
          </div>

          <nav className="primary-nav" aria-label="Primary">
            <NavLink
              to="/"
              end
              className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')}
            >
              Score a run
            </NavLink>
            <NavLink
              to="/history"
              className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')}
            >
              History
            </NavLink>
            <NavLink
              to="/model"
              className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')}
            >
              Model
            </NavLink>
          </nav>

          <button
            type="button"
            className="btn btn-secondary btn-sm theme-toggle"
            onClick={toggleTheme}
            aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
            aria-pressed={theme === 'dark'}
          >
            {theme === 'light' ? 'Dark mode' : 'Light mode'}
          </button>
        </div>
      </header>

      <div className="container">
        <ColdStartBanner phase={phase} onRetry={retryNow} />
      </div>

      <main id="main-content" className="container main-content" tabIndex={-1}>
        <Outlet />
      </main>

      <footer className="site-footer">
        <div className="container footer-inner">
          <p>
            Demo on synthetic data (AI4I 2020, CC BY 4.0). Not for real maintenance decisions.
          </p>
        </div>
      </footer>
    </div>
  )
}

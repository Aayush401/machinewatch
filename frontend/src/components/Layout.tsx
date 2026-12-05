import { Activity, Menu, Monitor, Moon, Sun, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'

import { useBackendReadiness } from '../hooks/useBackendReadiness'
import { useTheme, type ThemePreference } from '../hooks/useTheme'
import { ColdStartBanner } from './ColdStartBanner'

const NAV_ITEMS = [
  { to: '/', label: 'Overview', end: true },
  { to: '/score', label: 'Score & Save', end: false },
  { to: '/history', label: 'History', end: false },
  { to: '/model', label: 'Model', end: false },
] as const

const THEME_OPTIONS: Array<{ value: ThemePreference; label: string }> = [
  { value: 'system', label: 'System' },
  { value: 'light', label: 'Light' },
  { value: 'dark', label: 'Dark' },
]

export function Layout() {
  const { preference, setPreference } = useTheme()
  const { phase, retryNow } = useBackendReadiness()
  const [menuOpenPath, setMenuOpenPath] = useState<string | null>(null)
  const location = useLocation()
  const menuOpen = menuOpenPath === location.pathname
  const menuButtonRef = useRef<HTMLButtonElement | null>(null)
  const drawerRef = useRef<HTMLDivElement | null>(null)
  const wasMenuOpenRef = useRef(false)

  const closeMenu = (): void => setMenuOpenPath(null)
  const toggleMenu = (): void =>
    setMenuOpenPath((prev) => (prev === location.pathname ? null : location.pathname))

  useEffect(() => {
    if (!menuOpen) {
      if (wasMenuOpenRef.current) {
        menuButtonRef.current?.focus()
      }
      wasMenuOpenRef.current = false
      return
    }
    wasMenuOpenRef.current = true

    const drawer = drawerRef.current
    if (!drawer) {
      return
    }

    const focusables = (): HTMLElement[] =>
      Array.from(
        drawer.querySelectorAll<HTMLElement>(
          'a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      )

    const initial = focusables()[0]
    initial?.focus()

    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        event.preventDefault()
        setMenuOpenPath(null)
        return
      }
      if (event.key !== 'Tab') {
        return
      }
      const items = focusables()
      if (items.length === 0) {
        return
      }
      const first = items[0]
      const last = items[items.length - 1]
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }

    document.addEventListener('keydown', onKeyDown)
    return () => document.removeEventListener('keydown', onKeyDown)
  }, [menuOpen])

  const renderThemeControl = () => (
    <div className="theme-switcher" role="group" aria-label="Color theme">
      {THEME_OPTIONS.map((opt) => (
        <button
          key={opt.value}
          type="button"
          className={preference === opt.value ? 'theme-btn active' : 'theme-btn'}
          aria-pressed={preference === opt.value}
          onClick={() => setPreference(opt.value)}
        >
          {opt.value === 'system' && <Monitor size={14} aria-hidden="true" />}
          {opt.value === 'light' && <Sun size={14} aria-hidden="true" />}
          {opt.value === 'dark' && <Moon size={14} aria-hidden="true" />}
          <span>{opt.label}</span>
        </button>
      ))}
    </div>
  )

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <header className="site-header">
        <div className="container header-inner">
          <NavLink to="/" className="brand" aria-label="MachineWatch home">
            <span className="brand-mark" aria-hidden="true">
              <Activity size={18} />
            </span>
            <span>
              <span className="brand-title">MachineWatch</span>
              <span className="brand-subtitle">Telemetry Control Room</span>
            </span>
          </NavLink>

          <nav className="primary-nav desktop-only" aria-label="Primary">
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')}
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className="header-actions desktop-only">{renderThemeControl()}</div>

          <button
            ref={menuButtonRef}
            type="button"
            className="btn btn-secondary btn-sm mobile-menu-btn"
            aria-expanded={menuOpen}
            aria-controls="mobile-nav-drawer"
            aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
            onClick={toggleMenu}
          >
            {menuOpen ? <X size={18} aria-hidden="true" /> : <Menu size={18} aria-hidden="true" />}
            <span>Menu</span>
          </button>
        </div>

        {menuOpen && (
          <div
            id="mobile-nav-drawer"
            ref={drawerRef}
            className="mobile-drawer"
            role="dialog"
            aria-modal="true"
            aria-label="Site navigation"
          >
            <div className="mobile-drawer-header">
              <span className="brand-title">Navigation</span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={closeMenu}
                aria-label="Close navigation menu"
              >
                <X size={16} aria-hidden="true" />
                <span>Close</span>
              </button>
            </div>
            <nav className="mobile-nav" aria-label="Mobile primary">
              {NAV_ITEMS.map((item) => (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')}
                  onClick={closeMenu}
                >
                  {item.label}
                </NavLink>
              ))}
            </nav>
            <div className="mobile-theme-row">{renderThemeControl()}</div>
          </div>
        )}
      </header>

      <div className="container">
        <ColdStartBanner phase={phase} onRetry={retryNow} />
      </div>

      <main id="main-content" className="container main-content" tabIndex={-1}>
        <div key={location.pathname} className="page-fade">
          <Outlet />
        </div>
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

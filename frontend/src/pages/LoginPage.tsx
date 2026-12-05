import { Eye, EyeOff } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'

import { ApiClientError, postLogin } from '../api/client'
import { useAuth } from '../auth/useAuth'
import { useDocumentTitle } from '../hooks/useDocumentTitle'

interface RedirectState {
  from?: { pathname?: string; search?: string }
}

export function LoginPage() {
  useDocumentTitle('Log in — MachineWatch')
  const { setSession, sessionNotice, clearSessionNotice } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const state = (location.state ?? null) as RedirectState | null
  const redirectTo = state?.from?.pathname
    ? `${state.from.pathname}${state.from.search ?? ''}`
    : '/history'

  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const handleSubmit = async (event: FormEvent): Promise<void> => {
    event.preventDefault()
    clearSessionNotice()
    setErrorMessage(null)

    if (!username.trim() || !password) {
      setErrorMessage('Enter both your username and password.')
      return
    }

    setIsSubmitting(true)
    try {
      const authRes = await postLogin(username, password)
      setSession(authRes)
      navigate(redirectTo, { replace: true })
    } catch (err) {
      if (err instanceof ApiClientError) {
        setErrorMessage(err.message)
      } else {
        setErrorMessage('Unable to log in right now.')
      }
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <div className="page-stack auth-page">
      <section className="page-intro">
        <h1>Log in</h1>
        <p className="muted">
          Sign in to save telemetry runs to your private history and inspect your activity log.
        </p>
      </section>

      <section className="card auth-card" aria-labelledby="login-heading">
        <h2 id="login-heading">Account credentials</h2>

        {sessionNotice && (
          <div className="banner banner-info" role="status" aria-live="polite">
            <span>{sessionNotice}</span>
          </div>
        )}

        <div aria-live="polite">
          {errorMessage && (
            <div className="banner banner-error" role="alert">
              <span>{errorMessage}</span>
            </div>
          )}
        </div>

        <form onSubmit={(e) => void handleSubmit(e)} noValidate className="auth-form">
          <div className="field">
            <label htmlFor="login-username">Username</label>
            <input
              id="login-username"
              name="username"
              type="text"
              autoComplete="username"
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
            />
          </div>

          <div className="field">
            <label htmlFor="login-password">Password</label>
            <div className="password-wrap">
              <input
                id="login-password"
                name="password"
                type={showPassword ? 'text' : 'password'}
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm password-toggle"
                aria-pressed={showPassword}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
                onClick={() => setShowPassword((prev) => !prev)}
              >
                {showPassword ? <EyeOff size={15} aria-hidden="true" /> : <Eye size={15} aria-hidden="true" />}
              </button>
            </div>
          </div>

          <button type="submit" className="btn btn-primary" disabled={isSubmitting}>
            {isSubmitting ? 'Signing in...' : 'Log in'}
          </button>
        </form>

        <p className="muted auth-switch">
          Need an account?{' '}
          <Link to="/register" state={state ?? undefined}>
            Create a free demo account
          </Link>
        </p>
      </section>
    </div>
  )
}

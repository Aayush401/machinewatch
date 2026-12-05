import { AlertCircle, Eye, EyeOff } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'

import { ApiClientError, postRegister } from '../api/client'
import { useAuth } from '../auth/useAuth'
import { useDocumentTitle } from '../hooks/useDocumentTitle'

interface RedirectState {
  from?: { pathname?: string; search?: string }
}

const USERNAME_RE = /^[a-z0-9_.-]{3,32}$/

export function RegisterPage() {
  useDocumentTitle('Create account — MachineWatch')
  const { setSession, clearSessionNotice } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const state = (location.state ?? null) as RedirectState | null
  const redirectTo = state?.from?.pathname
    ? `${state.from.pathname}${state.from.search ?? ''}`
    : '/score'

  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const handleSubmit = async (event: FormEvent): Promise<void> => {
    event.preventDefault()
    clearSessionNotice()
    setErrorMessage(null)

    const normalized = username.trim().toLowerCase()
    if (!USERNAME_RE.test(normalized)) {
      setErrorMessage(
        'Username must be 3–32 characters using letters, digits, underscores, dots, or hyphens.',
      )
      return
    }
    if (password.length < 10 || password.length > 128) {
      setErrorMessage('Password must be between 10 and 128 characters.')
      return
    }
    if (password.toLowerCase() === normalized) {
      setErrorMessage('Password cannot be the same as the username.')
      return
    }

    setIsSubmitting(true)
    try {
      const authRes = await postRegister(normalized, password)
      setSession(authRes)
      navigate(redirectTo, { replace: true })
    } catch (err) {
      if (err instanceof ApiClientError) {
        const firstDetail = Object.values(err.fieldErrors)[0]
        setErrorMessage(firstDetail || err.message)
      } else {
        setErrorMessage('Unable to create account right now.')
      }
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <div className="page-stack auth-page">
      <section className="page-intro">
        <h1>Create a demo account</h1>
        <p className="muted">
          Save runs under your own private prediction history and audit log.
        </p>
      </section>

      <section className="card auth-card" aria-labelledby="register-heading">
        <h2 id="register-heading">Account details</h2>

        <p className="honesty-note" role="note">
          <AlertCircle size={15} aria-hidden="true" />
          <span>
            We store only your username, a password hash and your own runs. No email, so passwords
            cannot be reset.
          </span>
        </p>

        <div aria-live="polite">
          {errorMessage && (
            <div className="banner banner-error" role="alert">
              <span>{errorMessage}</span>
            </div>
          )}
        </div>

        <form onSubmit={(e) => void handleSubmit(e)} noValidate className="auth-form">
          <div className="field">
            <label htmlFor="reg-username">Username</label>
            <input
              id="reg-username"
              name="username"
              type="text"
              autoComplete="username"
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
            />
            <p className="field-hint">
              3–32 characters (lowercase letters, digits, <code>_</code>, <code>.</code>,{' '}
              <code>-</code>).
            </p>
          </div>

          <div className="field">
            <label htmlFor="reg-password">Passphrase</label>
            <div className="password-wrap">
              <input
                id="reg-password"
                name="password"
                type={showPassword ? 'text' : 'password'}
                autoComplete="new-password"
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
            <p className="field-hint">10–128 characters, not equal to your username.</p>
          </div>

          <button type="submit" className="btn btn-primary" disabled={isSubmitting}>
            {isSubmitting ? 'Creating account...' : 'Sign up'}
          </button>
        </form>

        <p className="muted auth-switch">
          Already registered?{' '}
          <Link to="/login" state={state ?? undefined}>
            Log in
          </Link>
        </p>
      </section>
    </div>
  )
}

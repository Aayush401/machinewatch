import { useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'

import { configureApiAuth } from '../api/client'
import type { TokenResponse, UserProfile } from '../types/api'
import { AuthContext, type AuthContextValue } from './useAuth'

const STORAGE_KEY = 'mw-auth-session'

interface StoredSession {
  token: string
  user: UserProfile
}

function readTokenExpMs(token: string): number | null {
  try {
    const parts = token.split('.')
    if (parts.length !== 3) {
      return null
    }
    const base64 = parts[1].replace(/-/g, '+').replace(/_/g, '/')
    const padded = base64 + '='.repeat((4 - (base64.length % 4)) % 4)
    const payload = JSON.parse(window.atob(padded)) as { exp?: unknown }
    return typeof payload.exp === 'number' ? payload.exp * 1000 : null
  } catch {
    return null
  }
}

function loadInitialSession(): StoredSession | null {
  try {
    const raw = window.sessionStorage.getItem(STORAGE_KEY)
    if (!raw) {
      return null
    }
    const parsed = JSON.parse(raw) as StoredSession
    if (!parsed?.token || !parsed?.user?.username) {
      window.sessionStorage.removeItem(STORAGE_KEY)
      return null
    }
    const expMs = readTokenExpMs(parsed.token)
    if (expMs !== null && expMs <= Date.now()) {
      window.sessionStorage.removeItem(STORAGE_KEY)
      return null
    }
    return parsed
  } catch {
    return null
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient()
  const [session, setSessionState] = useState<StoredSession | null>(() => loadInitialSession())
  const [sessionNotice, setSessionNotice] = useState<string | null>(null)
  const tokenRef = useRef<string | null>(session?.token ?? null)

  useEffect(() => {
    tokenRef.current = session?.token ?? null
  }, [session?.token])

  const logout = useCallback(
    (notice?: string) => {
      tokenRef.current = null
      setSessionState(null)
      if (notice) {
        setSessionNotice(notice)
      }
      try {
        window.sessionStorage.removeItem(STORAGE_KEY)
      } catch {
        // Ignore storage restrictions.
      }
      void queryClient.removeQueries({ queryKey: ['predictions'] })
      void queryClient.removeQueries({ queryKey: ['audit'] })
    },
    [queryClient],
  )

  const setSession = useCallback((authResponse: TokenResponse) => {
    const next: StoredSession = {
      token: authResponse.access_token,
      user: authResponse.user,
    }
    tokenRef.current = next.token
    setSessionNotice(null)
    setSessionState(next)
    try {
      window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next))
    } catch {
      // Token remains in React memory even if sessionStorage is unavailable.
    }
  }, [])

  const clearSessionNotice = useCallback(() => setSessionNotice(null), [])

  useEffect(() => {
    configureApiAuth(
      () => tokenRef.current,
      () => logout('Your session expired. Please log in again.'),
    )
  }, [logout])

  useEffect(() => {
    if (!session?.token) {
      return
    }
    const expMs = readTokenExpMs(session.token)
    if (expMs === null) {
      return
    }
    const remainingMs = expMs - Date.now()
    if (remainingMs <= 0) {
      const id = window.setTimeout(() => {
        logout('Your session expired. Please log in again.')
      }, 0)
      return () => window.clearTimeout(id)
    }
    const timer = window.setTimeout(() => {
      logout('Your session expired. Please log in again.')
    }, remainingMs)
    return () => window.clearTimeout(timer)
  }, [session?.token, logout])

  const value = useMemo<AuthContextValue>(
    () => ({
      token: session?.token ?? null,
      user: session?.user ?? null,
      isAuthenticated: Boolean(session?.token && session?.user),
      sessionNotice,
      clearSessionNotice,
      setSession,
      logout,
    }),
    [session, sessionNotice, clearSessionNotice, setSession, logout],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

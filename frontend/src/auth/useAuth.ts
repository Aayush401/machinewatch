import { createContext, useContext } from 'react'

import type { TokenResponse, UserProfile } from '../types/api'

export interface AuthContextValue {
  token: string | null
  user: UserProfile | null
  isAuthenticated: boolean
  sessionNotice: string | null
  clearSessionNotice: () => void
  setSession: (authResponse: TokenResponse) => void
  logout: (notice?: string) => void
}

export const AuthContext = createContext<AuthContextValue | null>(null)

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext)
  if (!ctx) {
    throw new Error('useAuth must be used inside AuthProvider')
  }
  return ctx
}

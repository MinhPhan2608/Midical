import { useCallback, useEffect, useState, type ReactNode } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { authApi, clearStoredToken, getStoredToken, setStoredToken } from '../lib/api'
import type { User } from '../types/api'
import { AuthContext } from './useAuth'

export function AuthProvider({ children }: { children: ReactNode }) {
  const qc = useQueryClient()
  const [user, setUser] = useState<User | null>(null)
  const [isLoading, setIsLoading] = useState<boolean>(() => Boolean(getStoredToken()))

  const refreshUser = useCallback(async () => {
    const token = getStoredToken()
    if (!token) {
      setUser(null)
      setIsLoading(false)
      return
    }
    try {
      const me = await authApi.me()
      setUser(me)
    } catch {
      clearStoredToken()
      qc.clear()
      setUser(null)
    } finally {
      setIsLoading(false)
    }
  }, [qc])

  useEffect(() => {
    if (!getStoredToken()) return
    let cancelled = false
    authApi
      .me()
      .then((me) => {
        if (!cancelled) setUser(me)
      })
      .catch(() => {
        if (!cancelled) {
          clearStoredToken()
          qc.clear()
          setUser(null)
        }
      })
      .finally(() => {
        if (!cancelled) setIsLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [qc])

  const login = async (email: string, password: string) => {
    const res = await authApi.login(email, password)
    qc.clear()
    setStoredToken(res.access_token)
    setUser(res.user)
  }

  const register = async (payload: {
    email: string
    password: string
    full_name: string
    role: 'HOSPITAL_ADMIN' | 'DOCTOR'
  }) => {
    const res = await authApi.register(payload)
    qc.clear()
    setStoredToken(res.access_token)
    setUser(res.user)
  }

  const logout = () => {
    clearStoredToken()
    qc.clear()
    setUser(null)
  }

  return (
    <AuthContext.Provider value={{ user, isLoading, login, register, logout, refreshUser }}>
      {children}
    </AuthContext.Provider>
  )
}

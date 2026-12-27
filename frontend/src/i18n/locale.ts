import { createContext, useContext } from 'react'
import type { Locale, MessageKey } from './messages'

export const LOCALE_STORAGE_KEY = 'se374_locale'

let activeLocale: Locale = 'en-US'

export function readInitialLocale(): Locale {
  try {
    const saved = localStorage.getItem(LOCALE_STORAGE_KEY)
    if (saved === 'en-US' || saved === 'vi-VN') {
      activeLocale = saved
      return saved
    }
  } catch {
    // ignore storage errors
  }
  return 'en-US'
}

export function getCurrentLocale(): Locale {
  return activeLocale
}

export function setCurrentLocaleValue(next: Locale): void {
  activeLocale = next
}

export interface I18nContextValue {
  locale: Locale
  setLocale: (next: Locale) => void
  t: (key: MessageKey, params?: Record<string, string | number>) => string
}

export const I18nContext = createContext<I18nContextValue | null>(null)

export function useI18n(): I18nContextValue {
  const ctx = useContext(I18nContext)
  if (!ctx) throw new Error('useI18n must be used inside I18nProvider')
  return ctx
}

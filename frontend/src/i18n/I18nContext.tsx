import { useCallback, useEffect, useState, type ReactNode } from 'react'
import { MESSAGES, type Locale, type MessageKey } from './messages'
import {
  I18nContext,
  LOCALE_STORAGE_KEY,
  readInitialLocale,
  setCurrentLocaleValue,
} from './locale'

export function I18nProvider({ children }: { children: ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(readInitialLocale)

  useEffect(() => {
    setCurrentLocaleValue(locale)
    document.documentElement.lang = locale
    try {
      localStorage.setItem(LOCALE_STORAGE_KEY, locale)
    } catch {
      // ignore
    }
  }, [locale])

  const setLocale = useCallback((next: Locale) => {
    setCurrentLocaleValue(next)
    setLocaleState(next)
  }, [])

  const t = useCallback(
    (key: MessageKey, params?: Record<string, string | number>): string => {
      let template: string = MESSAGES[locale][key] ?? MESSAGES['en-US'][key] ?? key
      if (params) {
        for (const [k, v] of Object.entries(params)) {
          template = template.replaceAll(`{${k}}`, String(v))
        }
      }
      return template
    },
    [locale]
  )

  return (
    <I18nContext.Provider value={{ locale, setLocale, t }}>
      {children}
    </I18nContext.Provider>
  )
}

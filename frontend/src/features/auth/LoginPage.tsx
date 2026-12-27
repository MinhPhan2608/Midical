import { useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router'
import { Network, ShieldCheck } from 'lucide-react'
import { useAuth } from '../../context/useAuth'
import { useI18n } from '../../i18n/locale'
import { Alert, Button, Card, Select, Tabs, TextField } from '../../ui'
import styles from './LoginPage.module.css'

type AuthMode = 'login' | 'register'

export function LoginPage() {
  const { login, register } = useAuth()
  const { locale, setLocale, t } = useI18n()
  const navigate = useNavigate()

  const [mode, setMode] = useState<AuthMode>('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [fullName, setFullName] = useState('')
  const [role, setRole] = useState<'HOSPITAL_ADMIN' | 'DOCTOR'>('HOSPITAL_ADMIN')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    setError(null)
    setSubmitting(true)
    try {
      if (mode === 'login') {
        await login(email.trim(), password)
        navigate('/dashboard')
      } else {
        await register({
          email: email.trim(),
          password,
          full_name: fullName.trim(),
          role,
        })
        navigate('/hospitals')
      }
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
        t('auth.errorFailed')
      setError(msg)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className={styles.page}>
      <header className={styles.topBar}>
        <div className={styles.brand}>
          <div className={styles.brandMark} aria-hidden="true">
            <Network size={16} />
          </div>
          <div>
            <div className={styles.brandName}>{t('common.appName')}</div>
            <div className={styles.brandSub}>{t('common.appSubtitle')}</div>
          </div>
        </div>

        <div
          className={styles.langToggle}
          role="group"
          aria-label={t('common.switchLanguage')}
        >
          <button
            type="button"
            className={[styles.langBtn, locale === 'en-US' ? styles.langBtnActive : '']
              .filter(Boolean)
              .join(' ')}
            aria-pressed={locale === 'en-US'}
            onClick={() => setLocale('en-US')}
          >
            EN
          </button>
          <button
            type="button"
            className={[styles.langBtn, locale === 'vi-VN' ? styles.langBtnActive : '']
              .filter(Boolean)
              .join(' ')}
            aria-pressed={locale === 'vi-VN'}
            onClick={() => setLocale('vi-VN')}
          >
            VI
          </button>
        </div>
      </header>

      <main className={styles.center}>
        <div className={styles.cardWrap}>
          <div className={styles.header}>
            <h1 className={styles.title}>{t('auth.pageTitle')}</h1>
            <p className={styles.subtitle}>{t('auth.pageSubtitle')}</p>
          </div>

          <Card>
            <form onSubmit={handleSubmit} className={styles.form}>
              <Tabs
                ariaLabel={t('auth.pageTitle')}
                value={mode}
                onChange={(next) => {
                  setMode(next)
                  setError(null)
                }}
                fullWidth
                options={[
                  { value: 'login', label: t('auth.tabSignIn') },
                  { value: 'register', label: t('auth.tabRegister') },
                ]}
              />

              {mode === 'register' && (
                <>
                  <TextField
                    label={t('auth.fullNameLabel')}
                    required
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder={t('auth.fullNamePlaceholder')}
                    autoComplete="name"
                  />

                  <Select
                    label={t('auth.roleLabel')}
                    value={role}
                    onChange={(e) => setRole(e.target.value as 'HOSPITAL_ADMIN' | 'DOCTOR')}
                  >
                    <option value="HOSPITAL_ADMIN">{t('auth.roleHospitalAdmin')}</option>
                    <option value="DOCTOR">{t('auth.roleDoctor')}</option>
                  </Select>
                </>
              )}

              <TextField
                label={t('auth.emailLabel')}
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder={t('auth.emailPlaceholder')}
                autoComplete="email"
              />

              <TextField
                label={t('auth.passwordLabel')}
                type="password"
                required
                minLength={6}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={t('auth.passwordPlaceholder')}
                autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
              />

              {error && <Alert tone="danger">{error}</Alert>}

              <Button type="submit" fullWidth isLoading={submitting}>
                {submitting
                  ? t('auth.submitting')
                  : mode === 'login'
                    ? t('auth.submitSignIn')
                    : t('auth.submitRegister')}
              </Button>
            </form>
          </Card>

          <div className={styles.privacyNote}>
            <ShieldCheck size={15} className={styles.privacyIcon} aria-hidden="true" />
            <span>{t('auth.privacyNote')}</span>
          </div>
        </div>
      </main>
    </div>
  )
}

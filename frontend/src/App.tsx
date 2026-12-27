import { BrowserRouter, Navigate, Route, Routes } from 'react-router'
import { QueryClientProvider } from '@tanstack/react-query'
import { queryClient } from './app/query-client'
import { AppShell } from './app/layouts/AppShell'
import { AuthProvider } from './context/AuthContext'
import { useAuth } from './context/useAuth'
import { I18nProvider } from './i18n/I18nContext'
import { useI18n } from './i18n/locale'
import { LoginPage } from './features/auth/LoginPage'
import { DashboardPage } from './features/swarm/DashboardPage'
import { AdminMonitorPage } from './features/admin-monitor/AdminMonitorPage'
import { InferenceListPage } from './features/inference/InferenceListPage'
import { InferenceDetailPage } from './features/inference/InferenceDetailPage'
import { HospitalsPage } from './features/hospitals/HospitalsPage'
import { LedgerPage } from './features/ledger/LedgerPage'
import { Spinner } from './ui'

function ProtectedRoutes() {
  const { user, isLoading } = useAuth()
  const { t } = useI18n()

  if (isLoading) {
    return (
      <div
        style={{
          minBlockSize: '100vh',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
        }}
      >
        <Spinner label={t('shell.loadingSession')} />
      </div>
    )
  }
  if (!user) {
    return <Navigate to="/login" replace />
  }
  return <AppShell />
}

export function App() {
  return (
    <I18nProvider>
      <QueryClientProvider client={queryClient}>
        <AuthProvider>
          <BrowserRouter>
            <Routes>
              <Route path="/login" element={<LoginPage />} />
              <Route element={<ProtectedRoutes />}>
                <Route path="/dashboard" element={<DashboardPage />} />
                <Route path="/admin/network" element={<AdminMonitorPage />} />
                <Route path="/inference" element={<InferenceListPage />} />
                <Route path="/inference/:caseId" element={<InferenceDetailPage />} />
                <Route path="/hospitals" element={<HospitalsPage />} />
                <Route path="/ledger" element={<LedgerPage />} />
              </Route>
              <Route path="*" element={<Navigate to="/dashboard" replace />} />
            </Routes>
          </BrowserRouter>
        </AuthProvider>
      </QueryClientProvider>
    </I18nProvider>
  )
}

export default App

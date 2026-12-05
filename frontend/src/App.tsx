import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { lazy, Suspense } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'

import { AuthProvider } from './auth/AuthContext'
import { RequireAuth } from './auth/RequireAuth'
import { Layout } from './components/Layout'
import { LandingPage } from './pages/LandingPage'

const ScorePage = lazy(() =>
  import('./pages/ScorePage').then((m) => ({ default: m.ScorePage })),
)
const HistoryPage = lazy(() =>
  import('./pages/HistoryPage').then((m) => ({ default: m.HistoryPage })),
)
const ModelPage = lazy(() =>
  import('./pages/ModelPage').then((m) => ({ default: m.ModelPage })),
)
const LoginPage = lazy(() =>
  import('./pages/LoginPage').then((m) => ({ default: m.LoginPage })),
)
const RegisterPage = lazy(() =>
  import('./pages/RegisterPage').then((m) => ({ default: m.RegisterPage })),
)
const ActivityPage = lazy(() =>
  import('./pages/ActivityPage').then((m) => ({ default: m.ActivityPage })),
)
const BatchesPage = lazy(() =>
  import('./pages/BatchesPage').then((m) => ({ default: m.BatchesPage })),
)
const BatchUploadPage = lazy(() =>
  import('./pages/BatchUploadPage').then((m) => ({ default: m.BatchUploadPage })),
)
const BatchDetailPage = lazy(() =>
  import('./pages/BatchDetailPage').then((m) => ({ default: m.BatchDetailPage })),
)
const DashboardPage = lazy(() =>
  import('./pages/DashboardPage').then((m) => ({ default: m.DashboardPage })),
)
const MonitoringPage = lazy(() =>
  import('./pages/MonitoringPage').then((m) => ({ default: m.MonitoringPage })),
)

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30000,
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
})

function RouteFallback() {
  return (
    <div className="card skeleton-stack" aria-busy="true" aria-label="Loading page">
      <div className="skeleton-line" />
      <div className="skeleton-line" />
      <div className="skeleton-line" />
    </div>
  )
}

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <BrowserRouter>
          <Routes>
            <Route element={<Layout />}>
              <Route path="/" element={<LandingPage />} />
              <Route
                path="/dashboard"
                element={
                  <RequireAuth>
                    <Suspense fallback={<RouteFallback />}>
                      <DashboardPage />
                    </Suspense>
                  </RequireAuth>
                }
              />
              <Route
                path="/login"
                element={
                  <Suspense fallback={<RouteFallback />}>
                    <LoginPage />
                  </Suspense>
                }
              />
              <Route
                path="/register"
                element={
                  <Suspense fallback={<RouteFallback />}>
                    <RegisterPage />
                  </Suspense>
                }
              />
              <Route
                path="/score"
                element={
                  <RequireAuth>
                    <Suspense fallback={<RouteFallback />}>
                      <ScorePage />
                    </Suspense>
                  </RequireAuth>
                }
              />
              <Route
                path="/history"
                element={
                  <RequireAuth>
                    <Suspense fallback={<RouteFallback />}>
                      <HistoryPage />
                    </Suspense>
                  </RequireAuth>
                }
              />
              <Route
                path="/activity"
                element={
                  <RequireAuth>
                    <Suspense fallback={<RouteFallback />}>
                      <ActivityPage />
                    </Suspense>
                  </RequireAuth>
                }
              />
              <Route
                path="/batches"
                element={
                  <RequireAuth>
                    <Suspense fallback={<RouteFallback />}>
                      <BatchesPage />
                    </Suspense>
                  </RequireAuth>
                }
              />
              <Route
                path="/batches/new"
                element={
                  <RequireAuth>
                    <Suspense fallback={<RouteFallback />}>
                      <BatchUploadPage />
                    </Suspense>
                  </RequireAuth>
                }
              />
              <Route
                path="/batches/:id"
                element={
                  <RequireAuth>
                    <Suspense fallback={<RouteFallback />}>
                      <BatchDetailPage />
                    </Suspense>
                  </RequireAuth>
                }
              />
              <Route
                path="/monitoring"
                element={
                  <RequireAuth>
                    <Suspense fallback={<RouteFallback />}>
                      <MonitoringPage />
                    </Suspense>
                  </RequireAuth>
                }
              />
              <Route
                path="/model"
                element={
                  <Suspense fallback={<RouteFallback />}>
                    <ModelPage />
                  </Suspense>
                }
              />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </AuthProvider>
    </QueryClientProvider>
  )
}

export default App

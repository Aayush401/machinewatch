import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { lazy, Suspense } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'

import { Layout } from './components/Layout'

const LandingPage = lazy(() =>
  import('./pages/LandingPage').then((m) => ({ default: m.LandingPage })),
)
const ScorePage = lazy(() =>
  import('./pages/ScorePage').then((m) => ({ default: m.ScorePage })),
)
const HistoryPage = lazy(() =>
  import('./pages/HistoryPage').then((m) => ({ default: m.HistoryPage })),
)
const ModelPage = lazy(() =>
  import('./pages/ModelPage').then((m) => ({ default: m.ModelPage })),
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
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route
              path="/"
              element={
                <Suspense fallback={<RouteFallback />}>
                  <LandingPage />
                </Suspense>
              }
            />
            <Route
              path="/score"
              element={
                <Suspense fallback={<RouteFallback />}>
                  <ScorePage />
                </Suspense>
              }
            />
            <Route
              path="/history"
              element={
                <Suspense fallback={<RouteFallback />}>
                  <HistoryPage />
                </Suspense>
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
    </QueryClientProvider>
  )
}

export default App

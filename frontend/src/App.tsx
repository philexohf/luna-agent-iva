import { ConfigProvider, theme as antdTheme } from 'antd'
import zhCN from 'antd/locale/zh_CN'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { WorkbenchPage } from './pages/WorkbenchPage'

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
})

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <ConfigProvider
        locale={zhCN}
        theme={{
          algorithm: antdTheme.darkAlgorithm,
          token: {
            colorPrimary: '#d9a441',
            colorInfo: '#d9a441',
            colorBgBase: '#111214',
            colorTextBase: '#e6e9f0',
            colorBorder: '#2c3037',
            borderRadius: 7,
            fontSize: 13,
          },
          components: {
            Layout: { bodyBg: '#0c0d0f', headerBg: '#141619' },
            Modal: { contentBg: '#14161a' },
            Table: { headerBg: '#15171b' },
          },
        }}
      >
        <WorkbenchPage />
      </ConfigProvider>
    </QueryClientProvider>
  )
}

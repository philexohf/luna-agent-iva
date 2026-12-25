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
            colorPrimary: '#5b8cff',
            colorBgBase: '#11151f',
            colorTextBase: '#e6e9f0',
            colorBorder: '#2a3142',
            borderRadius: 8,
            fontSize: 13,
          },
          components: {
            Layout: { bodyBg: '#0c0f16', headerBg: '#141925' },
            Modal: { contentBg: '#161b28' },
            Table: { headerBg: '#141925' },
          },
        }}
      >
        <WorkbenchPage />
      </ConfigProvider>
    </QueryClientProvider>
  )
}

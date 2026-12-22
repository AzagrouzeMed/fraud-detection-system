
import { useEffect, useState } from 'react'
import './App.css'

const API = 'http://127.0.0.1:8000'

const MODEL_FEATURES = [
  'Time',
  ...Array.from({ length: 28 }, (_, i) => `V${i + 1}`),
  'Amount'
]

const LIMIT = 20

// ==================================================
// MAIN APPLICATION
// ==================================================

function App() {
  const [page, setPage] = useState('Dashboard')
  const [stats, setStats] = useState(null)
  const [transactions, setTransactions] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  // Charger les statistiques et les transactions
  async function loadData() {
    try {
      setError('')

      const [statsResponse, transactionsResponse] =
        await Promise.all([
          fetch(`${API}/stats`),
          fetch(`${API}/transactions`)
        ])

      if (!statsResponse.ok || !transactionsResponse.ok) {
        throw new Error('Unable to retrieve dashboard data.')
      }

      const statsData = await statsResponse.json()
      const transactionsData = await transactionsResponse.json()

      setStats(statsData)

      setTransactions(
        Array.isArray(transactionsData)
          ? transactionsData
          : transactionsData.transactions || []
      )

    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadData()
  }, [])

  const menu = [
    { name: 'Dashboard', icon: '▦' },
    { name: 'Transactions', icon: '⇄' },
    { name: 'Detection', icon: '⌕' },
    { name: 'Model Performance', icon: '▥' }
  ]

  return (
    <div className="app">

      {/* SIDEBAR */}
      <aside className="sidebar">

        <div className="brand">
          <div className="brand-icon">F</div>

          <div>
            <h2>FraudShield</h2>
            <span>Bank Security System</span>
          </div>
        </div>

        <div className="menu-label">MAIN MENU</div>

        <nav>
          {menu.map(item => (
            <button
              key={item.name}
              className={
                page === item.name
                  ? 'nav-item active'
                  : 'nav-item'
              }
              onClick={() => setPage(item.name)}
            >
              <span className="nav-icon">{item.icon}</span>
              {item.name}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">

          <div className="system-status">
            <span className="status-dot"></span>

            <div>
              <strong>System Online</strong>
              <small>API connection</small>
            </div>
          </div>

          <p>Bank Fraud Detection</p>
          <small>Powered by Apache Spark</small>

        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">

        {/* TOPBAR */}
        <header className="topbar">

          <div>
            <span className="breadcrumb">Workspace /</span>
            <strong>{page}</strong>
          </div>

          <div className="topbar-right">

            <button
              className="refresh-btn"
              onClick={() => {
                setLoading(true)
                loadData()
              }}
            >
              ↻ Refresh
            </button>

            <div className="avatar">AD</div>

          </div>
        </header>

        {/* CONTENT */}
        <section className="content">

          <div className="welcome">

            <div>
              <span className="eyebrow">
                FRAUD MONITORING CENTER
              </span>

              <h1>
                {page === 'Dashboard'
                  ? 'Overview Dashboard'
                  : page}
              </h1>

              <p>
                Monitor and analyze your banking transactions in real time.
              </p>
            </div>

            <span className="date-label">
              ● Live monitoring
            </span>

          </div>

          {error && (
            <div className="error-message">
              {error}
            </div>
          )}

          {/* ========================================
              DASHBOARD
          ======================================== */}

          {page === 'Dashboard' && (
            <>

              <div className="section-title">
                <h3>Key Statistics</h3>
                <span>Data from PostgreSQL</span>
              </div>

              <div className="stats-grid">

                <StatCard
                  title="Total Transactions"
                  value={
                    loading
                      ? '...'
                      : stats?.total_transactions ?? 0
                  }
                  icon="⇄"
                  color="blue"
                />

                <StatCard
                  title="Fraudulent Transactions"
                  value={
                    loading
                      ? '...'
                      : stats?.fraud_transactions ?? 0
                  }
                  icon="⚠"
                  color="red"
                />

                <StatCard
                  title="Normal Transactions"
                  value={
                    loading
                      ? '...'
                      : stats?.normal_transactions ?? 0
                  }
                  icon="✓"
                  color="green"
                />

                <StatCard
                  title="Fraud Rate"
                  value={
                    loading
                      ? '...'
                      : `${stats?.fraud_rate ?? 0}%`
                  }
                  icon="◉"
                  color="purple"
                />

              </div>

              {/* DASHBOARD CHARTS */}
              <DashboardCharts
                transactions={transactions}
              />

              {/* RECENT TRANSACTIONS */}
              <div className="section-title">

                <h3>Recent Transactions</h3>

                <button
                  className="text-btn"
                  onClick={() => setPage('Transactions')}
                >
                  View all →
                </button>

              </div>

              <TransactionTable
                transactions={transactions.slice(0, 5)}
              />

              {/* INFORMATION CARDS */}
              <div className="bottom-grid">

                <div className="info-card">

                  <span className="info-icon">✦</span>

                  <h3>AI Fraud Detection</h3>

                  <p>
                    Transactions are analyzed using our Random Forest model
                    trained with Apache Spark.
                  </p>

                </div>

                <div className="info-card">

                  <span className="info-icon">⌘</span>

                  <h3>Backend Status</h3>

                  <p>
                    FastAPI and PostgreSQL provide prediction services
                    and transaction storage.
                  </p>

                  <span className="connected">
                    ● Connected
                  </span>

                </div>

              </div>

            </>
          )}

          {/* ========================================
              TRANSACTIONS
          ======================================== */}

          {page === 'Transactions' && (
            <>

              <div className="section-title">

                <h3>Transaction History</h3>

                <span>
                  {transactions.length} records retrieved
                </span>

              </div>

              <TransactionTable
                transactions={transactions}
              />

            </>
          )}

          {/* ========================================
              DETECTION
          ======================================== */}

          {page === 'Detection' && (
            <DetectionPage
              onPredictionSaved={loadData}
            />
          )}

          {/* ========================================
              MODEL PERFORMANCE
          ======================================== */}

          {page === 'Model Performance' && (

            <div className="performance-page">

              <div className="performance-heading">

                <div>
                  <span className="performance-overline">
                    MODEL EVALUATION
                  </span>

                  <h2>Random Forest Performance</h2>

                  <p>
                    Evaluation metrics of the trained fraud detection model.
                  </p>
                </div>

                <span className="performance-status">
                  ● Model trained
                </span>

              </div>

              <div className="performance-grid">

                {[
                  {
                    label: 'PR-AUC',
                    value: '82.76%',
                    width: '82.76%',
                    color: 'blue',
                    desc: 'Precision-Recall area'
                  },
                  {
                    label: 'Precision',
                    value: '79.59%',
                    width: '79.59%',
                    color: 'purple',
                    desc: 'Fraud predictions accuracy'
                  },
                  {
                    label: 'Recall',
                    value: '82.11%',
                    width: '82.11%',
                    color: 'green',
                    desc: 'Frauds correctly detected'
                  },
                  {
                    label: 'F1-score',
                    value: '80.83%',
                    width: '80.83%',
                    color: 'orange',
                    desc: 'Precision and recall balance'
                  }

                ].map(metric => (

                  <div
                    className="performance-card"
                    key={metric.label}
                  >

                    <div className="performance-card-top">
                      <span>{metric.label}</span>

                      <span
                        className={`metric-dot ${metric.color}`}
                      ></span>
                    </div>

                    <h3>{metric.value}</h3>

                    <div className="metric-track">

                      <div
                        className={`metric-fill ${metric.color}`}
                        style={{ width: metric.width }}
                      ></div>

                    </div>

                    <small>{metric.desc}</small>

                  </div>

                ))}

              </div>

              <div className="performance-details">

                {/* TRAINING CONFIGURATION */}
                <div className="performance-panel">

                  <div className="performance-panel-heading">

                    <div>
                      <span className="performance-overline">
                        MODEL DETAILS
                      </span>

                      <h3>Training Configuration</h3>
                    </div>

                    <span className="model-tag">
                      Random Forest
                    </span>

                  </div>

                  <div className="config-list">

                    <div>
                      <span>Number of trees</span>
                      <strong>150</strong>
                    </div>

                    <div>
                      <span>Maximum depth</span>
                      <strong>12</strong>
                    </div>

                    <div>
                      <span>Minimum instances per node</span>
                      <strong>5</strong>
                    </div>

                    <div>
                      <span>Feature dimension</span>
                      <strong>30</strong>
                    </div>

                    <div>
                      <span>Framework</span>
                      <strong>Apache Spark MLlib</strong>
                    </div>

                  </div>

                </div>

                {/* MODEL SUMMARY */}
                <div className="performance-panel model-summary">

                  <span className="performance-overline">
                    EVALUATION SUMMARY
                  </span>

                  <h3>Fraud Detection Model</h3>

                  <p>
                    The Random Forest model analyzes transaction features
                    to distinguish potentially fraudulent transactions
                    from normal ones.
                  </p>

                  <div className="summary-item">
                    <span>Model type</span>
                    <strong>Supervised Learning</strong>
                  </div>

                  <div className="summary-item">
                    <span>Classification</span>
                    <strong>Binary (Fraud / Normal)</strong>
                  </div>

                  <div className="summary-item">
                    <span>Processing</span>
                    <strong>Apache Spark</strong>
                  </div>

                </div>

              </div>

            </div>
          )}

        </section>
      </main>
    </div>
  )
}


// ==================================================
// DETECTION PAGE
// ==================================================

function DetectionPage({ onPredictionSaved }) {

  const [items, setItems] = useState([])
  const [selectedId, setSelectedId] = useState('')
  const [offset, setOffset] = useState(0)
  const [filter, setFilter] = useState('all')
  const [total, setTotal] = useState(0)

  const [loadingList, setLoadingList] = useState(true)
  const [submitting, setSubmitting] = useState(false)

  const [result, setResult] = useState(null)
  const [formError, setFormError] = useState('')

  // ========================================
  // LOAD DATASET TRANSACTIONS
  // ========================================

  useEffect(() => {

    let cancelled = false

    async function loadDataset() {

      try {

        setLoadingList(true)
        setFormError('')

        const params = new URLSearchParams({
          limit: String(LIMIT),
          offset: String(offset)
        })

        if (filter !== 'all') {
          params.set('class_filter', filter)
        }

        const response = await fetch(
          `${API}/dataset/transactions?${params}`
        )

        const data = await response.json()

        if (!response.ok) {
          throw new Error(
            data.detail || 'Unable to load transactions.'
          )
        }

        if (cancelled) return

        const loadedItems = data.items || []

        setItems(loadedItems)
        setTotal(data.total || 0)

        setSelectedId(
          loadedItems.length
            ? String(loadedItems[0].id)
            : ''
        )

        setResult(null)

      } catch (err) {

        if (cancelled) return

        setFormError(err.message)
        setItems([])
        setTotal(0)
        setSelectedId('')

      } finally {

        if (!cancelled) {
          setLoadingList(false)
        }

      }
    }

    loadDataset()

    return () => {
      cancelled = true
    }

  }, [offset, filter])


  // ========================================
  // SELECTED TRANSACTION
  // ========================================

  const selectedTransaction = items.find(
    tx => String(tx.id) === selectedId
  )


  // ========================================
  // FILTER
  // ========================================

  function handleFilterChange(value) {

    setFilter(value)
    setOffset(0)
    setResult(null)
    setFormError('')

  }


  // ========================================
  // RESET
  // ========================================

  function resetForm() {

    setResult(null)
    setFormError('')

  }


  // ========================================
  // AUTOMATIC FRAUD DETECTION
  // ========================================

  async function handleSubmit(event) {

    event.preventDefault()

    setFormError('')
    setResult(null)

    if (!selectedId) {

      setFormError(
        'Please select a transaction first.'
      )

      return
    }

    try {

      setSubmitting(true)

      // STEP 1: RETRIEVE ORIGINAL TRANSACTION

      const detailResponse = await fetch(
        `${API}/dataset/transactions/${selectedId}`
      )

      const detailData = await detailResponse.json()

      if (!detailResponse.ok) {

        throw new Error(
          detailData.detail ||
          'Unable to retrieve transaction data.'
        )

      }

      const transaction = detailData.transaction

      if (!transaction) {
        throw new Error(
          'Transaction data was not found.'
        )
      }


      // STEP 2: VALIDATE ALL 30 FEATURES

      const valid = MODEL_FEATURES.every(name => {

        const value = transaction[name]

        return (
          value !== null &&
          value !== undefined &&
          value !== '' &&
          Number.isFinite(Number(value))
        )

      })

      if (!valid) {

        throw new Error(
          'Invalid or missing transaction features.'
        )

      }


      // STEP 3: BUILD THE CORRECT PAYLOAD
      // IMPORTANT: 30 FEATURES, NOT ONLY V1-V28

      const payload = Object.fromEntries(

        MODEL_FEATURES.map(name => [
          name,
          Number(transaction[name])
        ])

      )


      // STEP 4: SEND DATA TO FASTAPI

      const response = await fetch(`${API}/predict`, {

        method: 'POST',

        headers: {
          'Content-Type': 'application/json'
        },

        body: JSON.stringify(payload)

      })

      const data = await response.json()

      if (!response.ok) {

        throw new Error(
          data.detail || 'Prediction failed.'
        )

      }


      // STEP 5: VALIDATE MODEL RESULT

      const prediction = Number(data.prediction)
      const probability = Number(data.fraud_probability)

      if (
        ![0, 1].includes(prediction) ||
        !Number.isFinite(probability) ||
        probability < 0 ||
        probability > 1
      ) {

        throw new Error(
          'Invalid prediction result.'
        )

      }


      // STEP 6: DISPLAY RESULT

      setResult({

        prediction,
        probability,

        message:
          data.message ||
          data.result ||
          'Prediction completed successfully.',

        transactionId: selectedId

      })


      // STEP 7: UPDATE DASHBOARD AND HISTORY

      if (onPredictionSaved) {
        await onPredictionSaved()
      }

    } catch (err) {

      setFormError(err.message)

    } finally {

      setSubmitting(false)

    }

  }


  const isFraud = result?.prediction === 1

  const probabilityPercent = result
    ? (result.probability * 100).toFixed(2)
    : '0.00'


  return (

    <div className="detection-page">

      {/* INTRODUCTION */}

      <div className="detection-intro">

        <div>

          <span className="detection-overline">
            INTELLIGENT TRANSACTION ANALYSIS
          </span>

          <h2>Fraud Detection Center</h2>

          <p>
            Select a banking transaction and let our
            Apache Spark Random Forest model analyze it automatically.
          </p>

        </div>

        <div className="model-indicator">
          <span className="status-dot"></span>
          Random Forest Active
        </div>

      </div>


      {/* MODEL INFORMATION */}

      <div className="detection-info-grid">

        <div className="detection-info-card">

          <div className="detection-info-icon blue">
            ⌘
          </div>

          <div>
            <strong>30 Features</strong>
            <span>Automatically retrieved</span>
          </div>

        </div>

        <div className="detection-info-card">

          <div className="detection-info-icon purple">
            ✦
          </div>

          <div>
            <strong>AI Analysis</strong>
            <span>Random Forest prediction</span>
          </div>

        </div>

        <div className="detection-info-card">

          <div className="detection-info-icon green">
            ◉
          </div>

          <div>
            <strong>Real-time</strong>
            <span>FastAPI integration</span>
          </div>

        </div>

      </div>


      {/* DETECTION FORM */}

      <form
        className="detection-form"
        onSubmit={handleSubmit}
      >

        {/* STEP 01 */}

        <div className="form-heading">

          <div>

            <span className="form-step">
              STEP 01
            </span>

            <h3>Select a Transaction</h3>

            <p>
              Choose an existing transaction from the original dataset.
            </p>

          </div>

          <span className="feature-count">
            {total.toLocaleString()} TRANSACTIONS
          </span>

        </div>


        {/* FILTER */}

        <div className="field-group">

          <label htmlFor="transaction-filter">
            Transaction Category
          </label>

          <select
            id="transaction-filter"
            value={filter}
            onChange={e => handleFilterChange(e.target.value)}
            disabled={loadingList || submitting}
          >

            <option value="all">
              All transactions
            </option>

            <option value="0">
              Normal transactions
            </option>

            <option value="1">
              Fraudulent transactions
            </option>

          </select>

          <small>
            Filter the original dataset by its real classification.
            This classification is not sent to the prediction model.
          </small>

        </div>


        {/* TRANSACTION SELECTION */}

        <div className="field-group">

          <label htmlFor="transaction-select">
            Choose Transaction *
          </label>

          <select
            id="transaction-select"
            value={selectedId}
            onChange={e => {

              setSelectedId(e.target.value)
              setResult(null)
              setFormError('')

            }}
            disabled={
              loadingList ||
              submitting ||
              items.length === 0
            }
            required
          >

            {loadingList && (
              <option value="">
                Loading transactions...
              </option>
            )}

            {!loadingList && items.length === 0 && (
              <option value="">
                No transactions available
              </option>
            )}

            {items.map(tx => (

              <option
                key={tx.id}
                value={String(tx.id)}
              >
                #{tx.id} — Amount: {Number(tx.Amount).toFixed(2)}
                {' '}— Time: {tx.Time}
              </option>

            ))}

          </select>

          <small>
            Select one transaction to load its original data.
          </small>

        </div>


        {/* TRANSACTION INFORMATION */}

        {selectedTransaction && (

          <>

            <div className="form-divider"></div>

            <div className="form-heading features-heading">

              <div>

                <span className="form-step">
                  STEP 02
                </span>

                <h3>Transaction Information</h3>

                <p>
                  Transaction information retrieved automatically.
                </p>

              </div>

              <span className="feature-count">
                ID #{selectedTransaction.id}
              </span>

            </div>


            <div className="main-fields-grid">

              <div className="field-group">

                <label>Transaction Time</label>

                <div className="input-with-icon">

                  <span>◷</span>

                  <input
                    type="text"
                    value={selectedTransaction.Time ?? ''}
                    readOnly
                  />

                </div>

                <small>
                  Seconds elapsed since the first transaction.
                </small>

              </div>


              <div className="field-group">

                <label>Transaction Amount</label>

                <div className="input-with-icon">

                  <span>$</span>

                  <input
                    type="text"
                    value={
                      Number(selectedTransaction.Amount).toFixed(2)
                    }
                    readOnly
                  />

                </div>

                <small>
                  Original transaction amount.
                </small>

              </div>

            </div>


            <div className="feature-notice">

              <span>✓</span>

              <p>
                All 28 PCA features will be retrieved automatically
                from the dataset when you launch the analysis.
                No manual entry is required.
              </p>

            </div>

          </>

        )}


        {/* ERRORS */}

        {formError && (

          <div className="detection-error">

            <span>⚠</span>

            {formError}

          </div>

        )}


        {/* FORM ACTIONS */}

        <div className="form-divider"></div>

        <div className="form-actions">

          <div className="form-security">
            ◈ Secure AI-powered analysis
          </div>

          <div className="action-buttons">

            <button
              type="button"
              className="reset-btn"
              onClick={resetForm}
              disabled={submitting}
            >
              ↺ Reset
            </button>


            <button
              type="submit"
              className="analyze-btn"
              disabled={
                submitting ||
                loadingList ||
                !selectedId
              }
            >

              {submitting ? (

                <>
                  <span className="spinner"></span>
                  Analyzing...
                </>

              ) : (

                <>
                  Analyze Transaction <span>→</span>
                </>

              )}

            </button>

          </div>

        </div>


        {/* DATASET PAGINATION */}

        <div className="dataset-pagination">

          <button
            type="button"
            className="reset-btn"
            disabled={
              offset === 0 ||
              loadingList ||
              submitting
            }
            onClick={() => {
              setOffset(Math.max(0, offset - LIMIT))
            }}
          >
            ← Previous
          </button>

          <span>

            {total === 0

              ? '0 transactions'

              : `${offset + 1}–${Math.min(
                  offset + LIMIT,
                  total
                )} of ${total.toLocaleString()}`

            }

          </span>

          <button
            type="button"
            className="reset-btn"
            disabled={
              offset + LIMIT >= total ||
              loadingList ||
              submitting
            }
            onClick={() => {
              setOffset(offset + LIMIT)
            }}
          >
            Next →
          </button>

        </div>

      </form>


      {/* ========================================
          PREDICTION RESULT
      ======================================== */}

      {result && (

        <section
          className={`result-card ${
            isFraud
              ? 'fraud-result'
              : 'normal-result'
          }`}
        >

          {/* RESULT HEADER */}

          <div className="result-header">

            <div>

              <span className="form-step">
                ANALYSIS COMPLETE
              </span>

              <h3>Transaction Analysis Result</h3>

              <small>
                Dataset transaction #{result.transactionId}
              </small>

            </div>

            <span className="saved-indicator">
              ✓ Saved to database
            </span>

          </div>


          {/* RESULT MAIN */}

          <div className="result-main">

            <div className="result-status">

              <div
                className={`result-symbol ${
                  isFraud
                    ? 'fraud-symbol'
                    : 'normal-symbol'
                }`}
              >
                {isFraud ? '!' : '✓'}
              </div>

              <div>

                <span>Classification</span>

                <h2>
                  {isFraud
                    ? 'Fraud Detected'
                    : 'Normal Transaction'}
                </h2>

                <p>{result.message}</p>

              </div>

            </div>


            {/* FRAUD PROBABILITY */}

            <div className="probability-panel">

              <span>Fraud Probability</span>

              <strong>
                {probabilityPercent}%
              </strong>

              <div className="probability-track">

                <div
                  className={`probability-fill ${
                    isFraud
                      ? 'fraud-fill'
                      : 'normal-fill'
                  }`}
                  style={{
                    width: `${probabilityPercent}%`
                  }}
                ></div>

              </div>

              <small>
                Model output for the fraud class
              </small>

            </div>

          </div>


          {/* RESULT FOOTER */}

          <div className="result-footer">

            <span>
              ✓ Prediction generated successfully
            </span>

            <span>
              ✓ PostgreSQL transaction saved
            </span>

          </div>

        </section>

      )}


      {/* FOOTER NOTE */}

      <div className="detection-footer-note">

        <span>◈</span>

        Predictions are generated by the trained Random Forest model.
        Results depend on the quality and accuracy of the original dataset.

      </div>

    </div>

  )
}


// ==================================================
// DASHBOARD CHARTS
// ==================================================

function DashboardCharts({ transactions = [] }) {

  const total = transactions.length

  const fraudCount = transactions.filter(
    tx => Number(tx.prediction) === 1
  ).length

  const normalCount = total - fraudCount

  const fraudPercent = total
    ? (fraudCount / total) * 100
    : 0


  // Sort transactions by ID
  const recent = [...transactions]
    .sort((a, b) => Number(a.id) - Number(b.id))
    .slice(-8)


  // Fraud probability chart points
  const points = recent.map((tx, index) => {

    const probability = Math.max(
      0,
      Math.min(
        1,
        Number(tx.fraud_probability) || 0
      )
    )

    const x =
      45 +
      index * (
        470 / Math.max(recent.length - 1, 1)
      )

    const y = 160 - probability * 125

    return {
      x,
      y,
      probability,
      id: tx.id
    }

  })


  const linePoints = points
    .map(point => `${point.x},${point.y}`)
    .join(' ')


  return (

    <div className="dashboard-charts">

      {/* ========================================
          CHART 1: DONUT
      ======================================== */}

      <div className="chart-card">

        <div className="chart-heading">

          <div>

            <span className="chart-overline">
              TRANSACTION ANALYTICS
            </span>

            <h3>Transaction Distribution</h3>

            <p>
              Normal vs fraudulent transactions
            </p>

          </div>

          <span className="chart-icon">◉</span>

        </div>


        <div className="donut-layout">

          <div
            className="chart-donut"
            style={{

              background: total

                ? `conic-gradient(
                    #ef6478 0% ${fraudPercent}%,
                    #36c99a ${fraudPercent}% 100%
                  )`

                : '#26334b'

            }}
          >

            <div className="donut-center">

              <strong>{total}</strong>

              <span>Transactions</span>

            </div>

          </div>


          <div className="chart-legend">

            <div>

              <span className="legend-dot normal-dot"></span>

              <div>
                <strong>Normal</strong>
                <small>{normalCount} transactions</small>
              </div>

              <b>
                {total
                  ? ((normalCount / total) * 100).toFixed(1)
                  : '0.0'}%
              </b>

            </div>


            <div>

              <span className="legend-dot fraud-dot"></span>

              <div>
                <strong>Fraudulent</strong>
                <small>{fraudCount} transactions</small>
              </div>

              <b>
                {fraudPercent.toFixed(1)}%
              </b>

            </div>

          </div>

        </div>

      </div>


      {/* ========================================
          CHART 2: LINE
      ======================================== */}

      <div className="chart-card">

        <div className="chart-heading">

          <div>

            <span className="chart-overline">
              FRAUD MONITORING
            </span>

            <h3>Fraud Probability Trend</h3>

            <p>
              Fraud probability across recent transactions
            </p>

          </div>

          <span className="chart-icon">↗</span>

        </div>


        {points.length > 0 ? (

          <>

            <div className="line-chart">

              <svg
                viewBox="0 0 560 210"
                role="img"
                aria-label="Fraud probability trend for recent transactions"
              >

                {[0, 25, 50, 75, 100].map(value => {

                  const y = 160 - value * 1.25

                  return (

                    <g key={value}>

                      <line
                        x1="45"
                        y1={y}
                        x2="525"
                        y2={y}
                        stroke="#2b3850"
                        strokeDasharray="4 5"
                      />

                      <text
                        x="35"
                        y={y + 4}
                        textAnchor="end"
                        fill="#8795af"
                        fontSize="10"
                      >
                        {value}%
                      </text>

                    </g>

                  )

                })}


                {points.length > 1 && (

                  <polyline
                    points={linePoints}
                    fill="none"
                    stroke="#8b7cf6"
                    strokeWidth="3"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />

                )}


                {points.map(point => (

                  <g key={point.id}>

                    <circle
                      cx={point.x}
                      cy={point.y}
                      r="5"
                      fill="#8b7cf6"
                      stroke="#151f33"
                      strokeWidth="2"
                    />

                    <text
                      x={point.x}
                      y="187"
                      textAnchor="middle"
                      fill="#8795af"
                      fontSize="10"
                    >
                      #{point.id}
                    </text>

                  </g>

                ))}

              </svg>

            </div>


            <div className="chart-footer">

              <span>
                <i className="legend-dot purple-dot"></i>
                Fraud probability
              </span>

              <small>
                Last {points.length} transactions
              </small>

            </div>

          </>

        ) : (

          <div className="chart-empty">
            No transaction data available yet.
          </div>

        )}

      </div>

    </div>

  )

}


// ==================================================
// STATISTICS CARD
// ==================================================

function StatCard({ title, value, icon, color }) {

  return (

    <div className="stat-card">

      <div className={`stat-icon ${color}`}>
        {icon}
      </div>

      <p>{title}</p>

      <h2>{value}</h2>

      <span>● Database statistics</span>

    </div>

  )

}


// ==================================================
// FORMAT TRANSACTION TIME
// ==================================================

function formatTransactionTime(value) {

  const seconds = Number(value)

  if (!Number.isFinite(seconds)) {
    return '—'
  }

  const minutes = Math.floor(seconds / 60)

  const remainingSeconds = Math.floor(seconds % 60)

  if (minutes === 0) {
    return `${remainingSeconds} sec`
  }

  return `${minutes} min ${remainingSeconds} sec`

}


// ==================================================
// TRANSACTION TABLE
// ==================================================

function TransactionTable({ transactions = [] }) {

  return (

    <div className="table-card">

      <div className="table-wrapper">

        <table>

          <thead>

            <tr>
              <th>ID</th>
              <th>Time</th>
              <th>Amount</th>
              <th>Prediction</th>
              <th>Fraud Probability</th>
              <th>Status</th>
            </tr>

          </thead>


          <tbody>

            {transactions.length === 0 ? (

              <tr>

                <td colSpan="6" className="empty">
                  No transactions available
                </td>

              </tr>

            ) : (

              transactions.map((tx, index) => {

                const prediction = Number(tx.prediction)

                const probability =
                  Number(tx.fraud_probability)

                return (

                  <tr key={tx.id ?? index}>

                    <td>
                      #{tx.id ?? '—'}
                    </td>

                    <td>
                      {formatTransactionTime(
                        tx.transaction_time
                      )}
                    </td>

                    <td>
                      ${Number(tx.amount).toFixed(2)}
                    </td>

                    <td>
                      {tx.prediction ?? '—'}
                    </td>

                    <td>
                      {Number.isFinite(probability)
                        ? `${(probability * 100).toFixed(2)}%`
                        : '—'}
                    </td>

                    <td>

                      <span
                        className={
                          prediction === 1
                            ? 'badge-fraud'
                            : 'badge-normal'
                        }
                      >

                        {prediction === 1
                          ? 'Fraud'
                          : 'Normal'}

                      </span>

                    </td>

                  </tr>

                )

              })

            )}

          </tbody>

        </table>

      </div>

    </div>

  )

}


// ==================================================
// EXPORT
// ==================================================

export default App

import { useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, Download, FileSpreadsheet, Upload } from 'lucide-react'
import { useRef, useState, type ChangeEvent, type DragEvent, type KeyboardEvent } from 'react'
import { Link, useNavigate } from 'react-router-dom'

import { ApiClientError, downloadCsvWithAuth, uploadBatchCsv } from '../api/client'
import { useDocumentTitle } from '../hooks/useDocumentTitle'

const MAX_BYTES = 512 * 1024

type UploadPhase = 'idle' | 'uploading' | 'error'

function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`
  }
  return `${(bytes / 1024).toFixed(1)} KB`
}

function validateFileSelection(file: File): string | null {
  if (!file.name.toLowerCase().endsWith('.csv')) {
    return 'Please select a .csv file.'
  }
  if (file.size === 0) {
    return 'The selected CSV file is empty.'
  }
  if (file.size > MAX_BYTES) {
    return `File is ${formatBytes(file.size)}, which exceeds the 512 KB upload limit.`
  }
  return null
}

function describeUploadError(err: unknown): string {
  if (!(err instanceof ApiClientError)) {
    return 'Unexpected error while uploading CSV.'
  }
  if (err.status === 401) {
    return 'Session expired or authentication required. Please log in again.'
  }
  if (err.status === 409) {
    return err.message || 'Batch or row quota reached. Delete an older batch to free space.'
  }
  if (err.status === 413) {
    return 'CSV payload exceeds the 512 KB limit.'
  }
  if (err.status === 422) {
    return err.message || 'CSV headers or row count could not be accepted.'
  }
  if (err.status === 429) {
    return err.message || 'Batch upload rate limit reached (10/hour). Please wait and try again.'
  }
  return err.message
}

export function BatchUploadPage() {
  useDocumentTitle('Upload CSV Batch — MachineWatch')
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const inputRef = useRef<HTMLInputElement | null>(null)

  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [validationError, setValidationError] = useState<string | null>(null)
  const [uploadPhase, setUploadPhase] = useState<UploadPhase>('idle')
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [dragActive, setDragActive] = useState(false)
  const [downloadingTemplate, setDownloadingTemplate] = useState(false)

  const acceptFile = (file: File | undefined): void => {
    setUploadError(null)
    if (!file) {
      return
    }
    const err = validateFileSelection(file)
    if (err) {
      setSelectedFile(null)
      setValidationError(err)
      return
    }
    setValidationError(null)
    setSelectedFile(file)
  }

  const handleInputChange = (event: ChangeEvent<HTMLInputElement>): void => {
    acceptFile(event.target.files?.[0])
    event.target.value = ''
  }

  const handleDrop = (event: DragEvent<HTMLDivElement>): void => {
    event.preventDefault()
    setDragActive(false)
    acceptFile(event.dataTransfer.files?.[0])
  }

  const handleDragOver = (event: DragEvent<HTMLDivElement>): void => {
    event.preventDefault()
    if (!dragActive) {
      setDragActive(true)
    }
  }

  const handleDragLeave = (event: DragEvent<HTMLDivElement>): void => {
    event.preventDefault()
    setDragActive(false)
  }

  const handleDropzoneKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      inputRef.current?.click()
    }
  }

  const handleDownloadTemplate = async (): Promise<void> => {
    setUploadError(null)
    setDownloadingTemplate(true)
    try {
      await downloadCsvWithAuth('/api/v1/batches/template.csv', 'machinewatch-batch-template.csv')
    } catch (err) {
      setUploadError(
        err instanceof ApiClientError ? err.message : 'Failed to download CSV template.',
      )
    } finally {
      setDownloadingTemplate(false)
    }
  }

  const handleUpload = async (): Promise<void> => {
    if (!selectedFile || validationError) {
      return
    }
    setUploadPhase('uploading')
    setUploadError(null)
    try {
      const csvText = await selectedFile.text()
      const created = await uploadBatchCsv(csvText, selectedFile.name)
      await queryClient.invalidateQueries({ queryKey: ['batches'] })
      navigate(`/batches/${created.id}`)
    } catch (err) {
      setUploadPhase('error')
      setUploadError(describeUploadError(err))
    }
  }

  const isUploading = uploadPhase === 'uploading'

  return (
    <div className="page-stack">
      <section className="page-intro">
        <div className="card-header-row" style={{ marginBottom: 0 }}>
          <div>
            <h1>Upload CSV batch</h1>
            <p className="muted">
              Required headers: <span className="mono">type</span>,{' '}
              <span className="mono">air_temperature_k</span>,{' '}
              <span className="mono">process_temperature_k</span>,{' '}
              <span className="mono">rotational_speed_rpm</span>,{' '}
              <span className="mono">torque_nm</span>, <span className="mono">tool_wear_min</span>.
              Optional: <span className="mono">machine</span>,{' '}
              <span className="mono">run_label</span>.
            </p>
          </div>
          <div className="preset-actions">
            <Link to="/batches" className="btn btn-secondary">
              <ArrowLeft size={16} aria-hidden="true" />
              <span>Back to batches</span>
            </Link>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void handleDownloadTemplate()}
              disabled={downloadingTemplate}
            >
              <Download size={16} aria-hidden="true" />
              <span>{downloadingTemplate ? 'Downloading...' : 'Download template'}</span>
            </button>
          </div>
        </div>
      </section>

      <section className="card" aria-label="CSV file upload">
        <input
          ref={inputRef}
          id="batch-csv-file"
          type="file"
          accept=".csv,text/csv"
          className="sr-only"
          onChange={handleInputChange}
          disabled={isUploading}
        />

        <div
          className={dragActive ? 'dropzone dropzone-active' : 'dropzone'}
          tabIndex={0}
          role="button"
          aria-controls="batch-csv-file"
          aria-label="Choose a CSV file or drop one here. Press Enter or Space to browse."
          onClick={() => {
            if (!isUploading) {
              inputRef.current?.click()
            }
          }}
          onKeyDown={handleDropzoneKeyDown}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          <FileSpreadsheet size={28} aria-hidden="true" />
          <p className="dropzone-title">
            {selectedFile ? selectedFile.name : 'Drag and drop a CSV file here, or click to browse'}
          </p>
          <p className="muted dropzone-subtitle">
            {selectedFile
              ? `${formatBytes(selectedFile.size)} selected — press Upload & score below`
              : 'UTF-8 CSV up to 512 KB and 1,000 data rows'}
          </p>
        </div>

        <div className="batch-upload-actions">
          <label htmlFor="batch-csv-file" className="btn btn-secondary">
            Choose file
          </label>
          {selectedFile && !isUploading && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => {
                setSelectedFile(null)
                setValidationError(null)
                setUploadError(null)
              }}
            >
              Clear
            </button>
          )}
          <button
            type="button"
            className="btn btn-primary"
            disabled={!selectedFile || Boolean(validationError) || isUploading}
            onClick={() => void handleUpload()}
          >
            <Upload size={16} aria-hidden="true" />
            <span>{isUploading ? 'Scoring...' : 'Upload & score'}</span>
          </button>
        </div>

        {isUploading && (
          <div className="banner banner-info" role="status" aria-live="polite">
            <span className="banner-inline-msg">
              <span className="spinner" aria-hidden="true" />
              <span>Uploading CSV and scoring (this can take a few seconds on free hosting)…</span>
            </span>
          </div>
        )}

        {validationError && (
          <div className="banner banner-error" role="alert">
            <span>{validationError}</span>
          </div>
        )}

        {uploadError && (
          <div className="banner banner-error" role="alert">
            <span>{uploadError}</span>
          </div>
        )}
      </section>
    </div>
  )
}

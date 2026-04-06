import { useState, useCallback, useEffect, useRef } from "react";
import Navbar from "@/components/Navbar";
import ImageUpload from "@/components/ImageUpload";
import ControlPanel from "@/components/ControlPanel";
import ComparisonSlider from "@/components/ComparisonSlider";
import InferenceLoader from "@/components/InferenceLoader";
import EmptyState from "@/components/EmptyState";
import MetricsPanel from "@/components/MetricsPanel";
import ClassLegend from "@/components/ClassLegend";

import sampleDesert from "@/assets/sample-desert.jpg";

const API_URL = "http://localhost:8000";

const Index = () => {
  const [isDark, setIsDark] = useState(true);
  const [uploadedPreview, setUploadedPreview] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [hasResults, setHasResults] = useState(false);
  const [showErrors, setShowErrors] = useState(false);

  // Live model results
  const [segmentedUrl, setSegmentedUrl] = useState<string | null>(null);
  const [blendedUrl, setBlendedUrl] = useState<string | null>(null);
  const [inferenceTime, setInferenceTime] = useState(0);
  const [meanConfidence, setMeanConfidence] = useState(0);
  const [classStats, setClassStats] = useState<{ name: string; percentage: number; confidence?: number }[]>([]);
  const [benchmarkIoU, setBenchmarkIoU] = useState(0.54);

  // Store the raw File object for sending to backend
  const uploadedFileRef = useRef<File | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", isDark);
  }, [isDark]);

  useEffect(() => {
    document.documentElement.classList.add("dark");
    
    // Fetch real-time benchmark metrics
    const fetchMetrics = async () => {
      try {
        const response = await fetch(`${API_URL}/metrics`);
        if (response.ok) {
          const data = await response.json();
          setBenchmarkIoU(data.benchmarkIoU);
        }
      } catch (error) {
        console.error("Error fetching metrics:", error);
      }
    };
    fetchMetrics();
    const interval = setInterval(fetchMetrics, 30000); // Update every 30s
    return () => clearInterval(interval);
  }, []);

  const handleImageUpload = useCallback((file: File, preview: string) => {
    uploadedFileRef.current = file;
    setUploadedPreview(preview);
    setHasResults(false);
    setShowErrors(false);
    setSegmentedUrl(null);
    setBlendedUrl(null);
  }, []);

  const handleClear = useCallback(() => {
    uploadedFileRef.current = null;
    setUploadedPreview(null);
    setHasResults(false);
    setShowErrors(false);
    setSegmentedUrl(null);
    setBlendedUrl(null);
  }, []);

  const handleRunInference = useCallback(async () => {
    if (!uploadedFileRef.current) return;

    setIsRunning(true);
    setShowErrors(false);

    try {
      const formData = new FormData();
      formData.append("file", uploadedFileRef.current);

      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error("Inference failed");
      }

      const data = await response.json();

      setSegmentedUrl(data.segmentedUrl);
      setBlendedUrl(data.blendedUrl);
      setInferenceTime(data.inferenceTime);
      setMeanConfidence(data.meanConfidence || 0);
      setClassStats(data.classStats || []);
      setHasResults(true);
    } catch (error) {
      console.error("Inference error:", error);
      alert("Failed to connect to the model server. Make sure the backend is running: python backend/server.py");
    } finally {
      setIsRunning(false);
    }
  }, []);

  const handleDownload = (src: string, filename: string) => {
    const a = document.createElement("a");
    a.href = src;
    a.download = filename;
    a.click();
  };

  const originalImage = uploadedPreview || sampleDesert;

  // Use real confidence scores from model output for MetricsPanel
  const perClassConfidence = classStats.map((c) => ({
    name: c.name,
    confidence: (c.confidence || 0) / 100,
  }));

  return (
    <div className="min-h-screen bg-background transition-colors duration-300">
      {/* Subtle gradient background */}
      <div className="fixed inset-0 pointer-events-none">
        <div className="absolute top-0 left-1/4 w-96 h-96 bg-primary/5 rounded-full blur-3xl" />
        <div className="absolute bottom-0 right-1/4 w-96 h-96 bg-accent/5 rounded-full blur-3xl" />
      </div>

      <div className="relative z-10">
        <Navbar isDark={isDark} onToggleTheme={() => setIsDark(!isDark)} />

        <main className="max-w-7xl mx-auto px-6 py-8">
          {/* Main workspace */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left panel - Upload + Controls */}
            <div className="lg:col-span-4 space-y-4">
              <ImageUpload
                onImageUpload={handleImageUpload}
                preview={uploadedPreview}
                onClear={handleClear}
                disabled={isRunning}
              />
              <ControlPanel
                hasImage={!!uploadedPreview}
                isRunning={isRunning}
                hasResults={hasResults}
                showErrors={showErrors}
                onRunInference={handleRunInference}
                onToggleErrors={() => setShowErrors(!showErrors)}
                onDownloadSegmented={() =>
                  segmentedUrl && handleDownload(segmentedUrl, "segmented.png")
                }
                onDownloadErrors={() =>
                  blendedUrl && handleDownload(blendedUrl, "blended.png")
                }
              />
              {hasResults && <ClassLegend />}
            </div>

            {/* Right panel - Visualization */}
            <div className="lg:col-span-8">
              {isRunning ? (
                <InferenceLoader />
              ) : hasResults && blendedUrl ? (
                <ComparisonSlider
                  originalSrc={originalImage}
                  segmentedSrc={blendedUrl}
                  errorSrc={segmentedUrl || undefined}
                  showErrors={showErrors}
                />
              ) : (
                <EmptyState />
              )}
            </div>
          </div>

          {/* Metrics section */}
          {hasResults && (
            <div className="mt-8">
              <MetricsPanel
                inferenceTime={inferenceTime}
                meanConfidence={meanConfidence / 100}
                perClassConfidence={perClassConfidence}
                benchmarkIoU={benchmarkIoU}
              />
            </div>
          )}
        </main>
      </div>
    </div>
  );
};

export default Index;

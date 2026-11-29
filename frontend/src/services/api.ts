
/// <reference types="vite/client" />

// --------------------------------------------------
// 1. BACKEND API CONFIGURATION
// --------------------------------------------------

const API_BASE = (
  import.meta.env.VITE_API_BASE_URL ||
  "http://127.0.0.1:8000"
).replace(/\/+$/, "");

const REQUEST_TIMEOUT = 30000;

// --------------------------------------------------
// 2. RESPONSE TYPES
// --------------------------------------------------

export interface ReferenceSource {
  title: string;
  url: string;
  description?: string;
}

export interface ChatResponse {
  intent: string;
  intent_confidence: number;
  confidence_note?: string;
  reply: string;
  data?: Record<string, unknown> | null;
  sources?: ReferenceSource[];
}

export interface HealthResponse {
  status?: string;
  message?: string;
  ticker?: string;
  [key: string]: unknown;
}

// --------------------------------------------------
// 3. API ERROR HANDLING
// --------------------------------------------------

async function getErrorMessage(
  response: Response
): Promise<string> {
  try {
    const contentType = response.headers.get("content-type");

    if (contentType?.includes("application/json")) {
      const result = await response.json();

      if (typeof result.detail === "string") {
        return result.detail;
      }

      if (typeof result.message === "string") {
        return result.message;
      }

      return JSON.stringify(result);
    }

    const text = await response.text();

    return text || `Request failed: ${response.status}`;
  } catch {
    return `Request failed with status ${response.status}`;
  }
}

// --------------------------------------------------
// 4. GENERAL API REQUEST FUNCTION
// --------------------------------------------------

async function apiRequest<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const controller = new AbortController();

  const timeoutId = setTimeout(
    () => controller.abort(),
    REQUEST_TIMEOUT
  );

  try {
    const response = await fetch(
      `${API_BASE}${endpoint}`,
      {
        ...options,
        signal: controller.signal,
      }
    );

    if (!response.ok) {
      const errorMessage = await getErrorMessage(response);

      throw new Error(
        `Backend error (${response.status}): ${errorMessage}`
      );
    }

    return (await response.json()) as T;

  } catch (error: unknown) {
    if (error instanceof Error && error.name === "AbortError") {
      throw new Error(
        "The server took too long to respond. Please try again."
      );
    }

    if (
      error instanceof TypeError &&
      error.message.toLowerCase().includes("fetch")
    ) {
      throw new Error(
        "Cannot connect to the StockSense AI backend. Make sure the FastAPI server is running."
      );
    }

    throw error;

  } finally {
    clearTimeout(timeoutId);
  }
}

// --------------------------------------------------
// 5. SEND CHAT MESSAGE
// --------------------------------------------------

export async function sendChat(
  message: string
): Promise<ChatResponse> {
  const cleanedMessage = message.trim();

  if (!cleanedMessage) {
    throw new Error("Please enter a message.");
  }

  const result = await apiRequest<ChatResponse>(
    "/api/chat",
    {
      method: "POST",

      headers: {
        "Content-Type": "application/json",
      },

      body: JSON.stringify({
        message: cleanedMessage,
      }),
    }
  );

  if (
    !result ||
    typeof result.reply !== "string" ||
    typeof result.intent !== "string"
  ) {
    throw new Error(
      "The backend returned an invalid chatbot response."
    );
  }

  return {
    intent: result.intent,
    intent_confidence:
      typeof result.intent_confidence === "number"
        ? result.intent_confidence
        : 0,
    confidence_note: result.confidence_note,
    reply: result.reply,
    data: result.data ?? null,
    sources: Array.isArray(result.sources)
      ? result.sources.filter(
          (source) =>
            source &&
            typeof source.title === "string" &&
            typeof source.url === "string"
        )
      : [],
  };
}

// --------------------------------------------------
// 6. CHECK BACKEND HEALTH
// --------------------------------------------------

export async function getHealth(): Promise<HealthResponse> {
  return apiRequest<HealthResponse>(
    "/api/health",
    {
      method: "GET",
    }
  );
}

// --------------------------------------------------
// 7. GET LATEST STOCK INFORMATION
// --------------------------------------------------

export async function getLatestStock(): Promise<
  Record<string, unknown>
> {
  return apiRequest<Record<string, unknown>>(
    "/api/stock/latest",
    {
      method: "GET",
    }
  );
}

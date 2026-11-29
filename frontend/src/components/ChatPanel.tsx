
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

import {
  Bot,
  Send,
  UserRound,
  Sparkles,
  ExternalLink,
  RefreshCw,
  Mic,
  MicOff,
} from "lucide-react";

import { sendChat } from "../services/api";
import type { ReferenceSource } from "../services/api";

import {
  saveChat,
  loadChat,
} from "../services/firebase";

import type { User } from "firebase/auth";

// --------------------------------------------------
// SPEECH RECOGNITION TYPES
// --------------------------------------------------

interface SpeechRecognitionResultItem {
  transcript: string;
}

interface SpeechRecognitionResult {
  [index: number]: SpeechRecognitionResultItem;
  isFinal: boolean;
}

interface SpeechRecognitionEvent {
  resultIndex: number;
  results: SpeechRecognitionResult[];
}

interface SpeechRecognitionErrorEvent {
  error: string;
}

interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: SpeechRecognitionEvent) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEvent) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

interface SpeechWindow extends Window {
  SpeechRecognition?: new () => SpeechRecognitionLike;
  webkitSpeechRecognition?: new () => SpeechRecognitionLike;
}

// --------------------------------------------------
// 1. MESSAGE TYPE
// --------------------------------------------------

type Message = {
  id?: string;
  role: "user" | "assistant";
  text: string;
  intent?: string;
  intentConfidence?: number;
  confidenceNote?: string;
  sources?: ReferenceSource[];
};

// --------------------------------------------------
// 2. WELCOME MESSAGE
// --------------------------------------------------

const welcomeMessage: Message = {
  id: "welcome-message",
  role: "assistant",
  text:
    "Hello! I am Reliance StockSense AI. Ask me about Reliance Industries' latest available closing price, machine-learning direction estimates, company information, historical performance, company news, or technical indicators such as RSI and MACD.",
};

// --------------------------------------------------
// 3. SAFE REFERENCE URL VALIDATION
// --------------------------------------------------

function isSafeUrl(url: string): boolean {
  try {
    const parsedUrl = new URL(url);

    return (
      parsedUrl.protocol === "https:" ||
      parsedUrl.protocol === "http:"
    );
  } catch {
    return false;
  }
}

// --------------------------------------------------
// 4. CHAT PANEL COMPONENT
// --------------------------------------------------

export default function ChatPanel({
  user,
}: {
  user: User | null;
}) {
  // -----------------------------------------------
  // STATE
  // -----------------------------------------------

  const [messages, setMessages] = useState<Message[]>([
    welcomeMessage,
  ]);

  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);

  const [isListening, setIsListening] = useState(false);
  const [voiceError, setVoiceError] = useState("");

  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);

  // -----------------------------------------------
  // 5. STOP MICROPHONE WHEN COMPONENT IS REMOVED
  // -----------------------------------------------

  useEffect(() => {
    return () => {
      recognitionRef.current?.abort();
      recognitionRef.current = null;
    };
  }, []);

  // -----------------------------------------------
  // 6. VOICE SEARCH
  // -----------------------------------------------

  function toggleVoiceSearch() {
    // If already listening, stop recognition.
    if (isListening) {
      recognitionRef.current?.stop();
      setIsListening(false);
      return;
    }

    if (busy || historyLoading) {
      return;
    }

    setVoiceError("");

    const speechWindow = window as SpeechWindow;

    const SpeechRecognitionAPI =
      speechWindow.SpeechRecognition ||
      speechWindow.webkitSpeechRecognition;

    // Check browser support.
    if (!SpeechRecognitionAPI) {
      setVoiceError(
        "Voice search is not supported by this browser. Please use Google Chrome or Microsoft Edge."
      );
      return;
    }

    try {
      const recognition = new SpeechRecognitionAPI();

      recognition.lang = "en-IN";
      recognition.continuous = false;
      recognition.interimResults = false;

      recognition.onresult = (event) => {
        const transcript = Array.from(event.results)
          .map((result) => result[0].transcript)
          .join(" ")
          .trim();

        if (transcript) {
          setInput((previous) =>
            previous.trim()
              ? `${previous.trim()} ${transcript}`
              : transcript
          );

          setVoiceError("");
        }
      };

      recognition.onerror = (event) => {
        console.error("Voice recognition error:", event.error);

        const errorMessages: Record<string, string> = {
          "not-allowed":
            "Microphone permission was denied. Please allow microphone access in your browser.",
          "audio-capture":
            "No microphone was detected. Please check your microphone connection.",
          "no-speech":
            "No speech was detected. Please try speaking again.",
          network:
            "A network error occurred during voice recognition. Please try again.",
          "service-not-allowed":
            "Voice recognition is unavailable. Please check your browser permissions.",
          aborted:
            "Voice recognition was stopped.",
        };

        if (event.error !== "aborted") {
          setVoiceError(
            errorMessages[event.error] ||
            "Unable to recognize your speech. Please try again."
          );
        }

        setIsListening(false);
      };

      recognition.onend = () => {
        setIsListening(false);
        recognitionRef.current = null;
      };

      recognitionRef.current = recognition;
      recognition.start();

      setIsListening(true);

    } catch (error) {
      console.error("Unable to start voice recognition:", error);

      setIsListening(false);
      recognitionRef.current = null;

      setVoiceError(
        "Unable to start the microphone. Please check your browser permissions and try again."
      );
    }
  }

  // -----------------------------------------------
  // 7. AUTO-SCROLL TO LATEST MESSAGE
  // -----------------------------------------------

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: "smooth",
      block: "end",
    });
  }, [messages, busy, historyLoading]);

  // -----------------------------------------------
  // 8. LOAD FIREBASE CHAT HISTORY
  // -----------------------------------------------

  useEffect(() => {
    let active = true;

    async function fetchHistory() {
      if (!user) {
        setMessages([welcomeMessage]);
        setHistoryLoading(false);
        return;
      }

      setHistoryLoading(true);

      try {
        const history = await loadChat(user.uid);

        if (!active) return;

        const previousMessages: Message[] = history.map(
          (item) => ({
            id: item.id,
            role: item.role,
            text: item.text,
          })
        );

        setMessages(
          previousMessages.length > 0
            ? previousMessages
            : [welcomeMessage]
        );

      } catch (error) {
        console.error(
          "Unable to load chat history:",
          error
        );

        if (active) {
          setMessages([welcomeMessage]);
        }

      } finally {
        if (active) {
          setHistoryLoading(false);
        }
      }
    }

    void fetchHistory();

    return () => {
      active = false;
    };
  }, [user?.uid]);

  // -----------------------------------------------
  // 9. SAVE MESSAGE TO FIREBASE
  // -----------------------------------------------

  async function saveMessage(
    role: "user" | "assistant",
    text: string
  ) {
    if (!user) return;

    try {
      await saveChat(user.uid, role, text);

    } catch (error) {
      console.error(
        `Unable to save ${role} message:`,
        error
      );
    }
  }

  // -----------------------------------------------
  // 10. SEND MESSAGE TO BACKEND
  // -----------------------------------------------

  async function submit(
    event: FormEvent<HTMLFormElement>
  ) {
    event.preventDefault();

    const question = input.trim();

    if (
      !question ||
      busy ||
      historyLoading
    ) {
      return;
    }

    // Stop voice recognition before sending.
    if (isListening) {
      recognitionRef.current?.stop();
      setIsListening(false);
    }

    setVoiceError("");
    setInput("");

    const userMessage: Message = {
      role: "user",
      text: question,
    };

    setMessages((previous) => [
      ...previous,
      userMessage,
    ]);

    setBusy(true);

    try {
      await saveMessage("user", question);

      const result = await sendChat(question);

      const answer: Message = {
        role: "assistant",
        text: result.reply,
        intent: result.intent,
        intentConfidence: result.intent_confidence,
        confidenceNote: result.confidence_note,
        sources: result.sources ?? [],
      };

      setMessages((previous) => [
        ...previous,
        answer,
      ]);

      await saveMessage(
        "assistant",
        result.reply
      );

    } catch (error: unknown) {
      console.error("Chat API error:", error);

      const errorText =
        error instanceof Error
          ? error.message
          : "Something went wrong.";

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          text:
            `I encountered a problem while processing your question. ${errorText}`,
        },
      ]);

    } finally {
      setBusy(false);
    }
  }

  // -----------------------------------------------
  // 11. SUGGESTED QUESTIONS
  // -----------------------------------------------

  const suggestions = [
    "Predict Reliance stock tomorrow",
    "What is the latest Reliance price?",
    "Explain RSI and MACD",
    "Show recent Reliance company news",
    "What is the historical average price?",
    "How does your ML model work?",
  ];

  // -----------------------------------------------
  // 12. RENDER CHAT PANEL
  // -----------------------------------------------

  return (
    <section className="chat-card">

      {/* CHAT HEADER */}

      <div className="chat-heading">

        <div className="bot-avatar">
          <Bot size={22} />
        </div>

        <div>
          <h2>StockSense Assistant</h2>

          <p>
            Machine learning · NLP · Reliance Industries
          </p>
        </div>

        <span className="online-dot">
          ● Online
        </span>

      </div>

      {/* CHAT MESSAGES */}

      <div className="messages">

        {historyLoading && (
          <div className="typing">
            <RefreshCw size={14} className="loading-icon" />
            Loading your previous conversations...
          </div>
        )}

        {messages.map((message, index) => (

          <div
            className={`message-row ${message.role}`}
            key={message.id ?? `${message.role}-${index}`}
          >

            <div className="message-avatar">

              {message.role === "assistant"
                ? <Bot size={17} />
                : <UserRound size={17} />
              }

            </div>

            <div className="message-bubble">

              <p className="message-text">
                {message.text}
              </p>

              {message.intent && (
                <small className="intent-label">
                  Detected intent: {message.intent}
                </small>
              )}

              {typeof message.intentConfidence === "number" && (
                <small className="confidence-note">
                  NLP confidence:{" "}
                  {Math.round(
                    Math.max(
                      0,
                      Math.min(1, message.intentConfidence)
                    ) * 100
                  )}%
                </small>
              )}

              {message.confidenceNote && (
                <small className="confidence-note">
                  {message.confidenceNote}
                </small>
              )}

              {message.sources &&
                message.sources.some(
                  (source) => isSafeUrl(source.url)
                ) && (

                  <div className="message-sources">

                    <b>
                      <ExternalLink size={14} />
                      Reference sources
                    </b>

                    {message.sources
                      .filter(
                        (source) => isSafeUrl(source.url)
                      )
                      .map((source, sourceIndex) => (

                        <a
                          key={`${source.url}-${sourceIndex}`}
                          href={source.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="source-link"
                        >

                          <span>
                            {source.title}
                          </span>

                          <ExternalLink size={12} />

                        </a>

                      ))}

                  </div>

                )}

            </div>

          </div>

        ))}

        {busy && (
          <div className="typing">
            <Sparkles size={15} />
            StockSense is analysing your question…
          </div>
        )}

        <div ref={messagesEndRef} />

      </div>

      {/* SUGGESTED QUESTIONS */}

      <div className="suggestions">

        {suggestions.map((item) => (

          <button
            type="button"
            className="suggestion"
            key={item}
            disabled={busy || historyLoading}
            onClick={() => setInput(item)}
          >
            {item}
          </button>

        ))}

      </div>

      {/* VOICE SEARCH ERROR */}

      {voiceError && (
        <p className="voice-error" role="alert">
          {voiceError}
        </p>
      )}

      {/* CHAT INPUT */}

      <form
        className="chat-input"
        onSubmit={submit}
      >

        <input
          value={input}
          onChange={(event) =>
            setInput(event.target.value)
          }
          placeholder={
            isListening
              ? "Listening... Speak your question"
              : "Ask or speak something about Reliance..."
          }
          maxLength={1000}
          disabled={busy || historyLoading}
        />

        {/* MICROPHONE BUTTON */}

        <button
          type="button"
          className={`voice-button ${isListening ? "listening" : ""}`}
          onClick={toggleVoiceSearch}
          disabled={busy || historyLoading}
          aria-label={
            isListening
              ? "Stop voice search"
              : "Start voice search"
          }
          title={
            isListening
              ? "Stop listening"
              : "Speak your question"
          }
        >

          {isListening
            ? <MicOff size={18} />
            : <Mic size={18} />
          }

        </button>

        {/* SEND BUTTON */}

        <button
          type="submit"
          disabled={
            busy ||
            historyLoading ||
            !input.trim()
          }
          aria-label="Send message"
        >

          <Send size={18} />

        </button>

      </form>

      {/* VOICE STATUS */}

      {isListening && (
        <p className="voice-status">
          <span className="voice-pulse" />
          Listening... Speak now, then wait for the text to appear.
        </p>
      )}

      {/* FOOTER DISCLAIMER */}

      <p className="fine-print">

        <Sparkles size={12} />

        Educational information only — not investment advice.

      </p>

    </section>
  );
}

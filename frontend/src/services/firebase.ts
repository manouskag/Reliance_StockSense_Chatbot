
/// <reference types="vite/client" />

import { initializeApp, getApps, getApp } from "firebase/app";

import {
  getAuth,
  onAuthStateChanged,
  signOut,
  GoogleAuthProvider,
  signInWithPopup,
  type User,
} from "firebase/auth";

import {
  getFirestore,
  collection,
  addDoc,
  serverTimestamp,
  getDocs,
  query,
  orderBy,
  type Timestamp,
} from "firebase/firestore";

// --------------------------------------------------
// 1. FIREBASE ENVIRONMENT CONFIGURATION
// --------------------------------------------------

const env = import.meta.env;

const firebaseConfig = {
  apiKey: env.VITE_FIREBASE_API_KEY,
  authDomain: env.VITE_FIREBASE_AUTH_DOMAIN,
  projectId: env.VITE_FIREBASE_PROJECT_ID,
  storageBucket: env.VITE_FIREBASE_STORAGE_BUCKET,
  messagingSenderId: env.VITE_FIREBASE_MESSAGING_SENDER_ID,
  appId: env.VITE_FIREBASE_APP_ID,
};

// --------------------------------------------------
// 2. VALIDATE FIREBASE CONFIGURATION
// --------------------------------------------------

const requiredConfigValues = [
  firebaseConfig.apiKey,
  firebaseConfig.authDomain,
  firebaseConfig.projectId,
  firebaseConfig.appId,
];

export const firebaseConfigured = requiredConfigValues.every(
  (value) =>
    typeof value === "string" &&
    value.trim().length > 0 &&
    !value.startsWith("your_")
);

// --------------------------------------------------
// 3. INITIALIZE FIREBASE APPLICATION
// --------------------------------------------------

const existingApp = getApps().find(
  (firebaseApp) => firebaseApp.name === "[DEFAULT]"
);

const app = firebaseConfigured
  ? existingApp ?? initializeApp(firebaseConfig)
  : null;

// --------------------------------------------------
// 4. INITIALIZE FIREBASE SERVICES
// --------------------------------------------------

export const auth = app ? getAuth(app) : null;

export const db = app ? getFirestore(app) : null;

// --------------------------------------------------
// 5. GOOGLE AUTHENTICATION PROVIDER
// --------------------------------------------------

const googleProvider = new GoogleAuthProvider();

googleProvider.setCustomParameters({
  prompt: "select_account",
});

// --------------------------------------------------
// 6. GOOGLE LOGIN
// --------------------------------------------------

export async function signInWithGoogle(): Promise<User> {
  if (!auth) {
    throw new Error(
      "Firebase is not configured. Please check your frontend .env file."
    );
  }

  try {
    const result = await signInWithPopup(auth, googleProvider);

    return result.user;
  } catch (error: unknown) {
    const errorCode =
      typeof error === "object" &&
      error !== null &&
      "code" in error
        ? String(error.code)
        : "";

    const errorMessage =
      error instanceof Error
        ? error.message
        : "An unexpected authentication error occurred.";

    switch (errorCode) {
      case "auth/popup-closed-by-user":
        throw new Error(
          "Google sign-in was cancelled. Please try again."
        );

      case "auth/popup-blocked":
        throw new Error(
          "Your browser blocked the Google sign-in popup. Please allow popups."
        );

      case "auth/unauthorized-domain":
        throw new Error(
          "This domain is not authorized. Add it under Firebase Authentication > Settings > Authorized domains."
        );

      case "auth/operation-not-allowed":
        throw new Error(
          "Google sign-in is not enabled in Firebase Authentication."
        );

      case "auth/network-request-failed":
        throw new Error(
          "Network error. Please check your internet connection."
        );

      case "auth/account-exists-with-different-credential":
        throw new Error(
          "An account already exists with this email using another sign-in method."
        );

      case "auth/too-many-requests":
        throw new Error(
          "Too many login attempts. Please wait and try again."
        );

      default:
        throw new Error(errorMessage);
    }
  }
}

// --------------------------------------------------
// 7. MONITOR AUTHENTICATION STATE
// --------------------------------------------------

export function watchUser(
  callback: (user: User | null) => void
): () => void {
  if (!auth) {
    callback(null);
    return () => {};
  }

  return onAuthStateChanged(auth, callback);
}

// --------------------------------------------------
// 8. LOGOUT USER
// --------------------------------------------------

export async function logout(): Promise<void> {
  if (!auth) {
    throw new Error(
      "Firebase Authentication is not configured."
    );
  }

  await signOut(auth);
}

// --------------------------------------------------
// 9. SAVE CHAT MESSAGES TO FIRESTORE
// --------------------------------------------------

export async function saveChat(
  uid: string,
  role: "user" | "assistant",
  text: string
): Promise<void> {
  if (!db) {
    throw new Error(
      "Firebase Firestore is not configured."
    );
  }

  if (!uid.trim()) {
    throw new Error("A valid user ID is required.");
  }

  if (!text.trim()) {
    throw new Error("Chat message cannot be empty.");
  }

  await addDoc(
    collection(db, "users", uid, "chat_history"),
    {
      role,
      text: text.trim(),
      createdAt: serverTimestamp(),
    }
  );
}

// --------------------------------------------------
// 10. LOAD PREVIOUS CHAT MESSAGES
// --------------------------------------------------

export interface ChatHistoryMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  createdAt: Timestamp | null;
}

export async function loadChat(
  uid: string
): Promise<ChatHistoryMessage[]> {
  if (!db) {
    throw new Error(
      "Firebase Firestore is not configured."
    );
  }

  if (!uid.trim()) {
    throw new Error("A valid user ID is required.");
  }

  const chatQuery = query(
    collection(db, "users", uid, "chat_history"),
    orderBy("createdAt", "asc")
  );

  const snapshot = await getDocs(chatQuery);

  return snapshot.docs
    .map((document) => {
      const data = document.data();

      if (
        (data.role !== "user" && data.role !== "assistant") ||
        typeof data.text !== "string"
      ) {
        return null;
      }

      return {
        id: document.id,
        role: data.role,
        text: data.text,
        createdAt: data.createdAt ?? null,
      };
    })
    .filter(
      (message): message is ChatHistoryMessage =>
        message !== null
    );
}

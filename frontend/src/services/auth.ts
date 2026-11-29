
import {
  signInWithGoogle,
  logout,
} from "./firebase";

// --------------------------------------------------
// 1. GOOGLE LOGIN
// --------------------------------------------------

export interface AuthUser {
  uid: string;
  name: string | null;
  email: string | null;
  photo: string | null;
}

export async function loginWithGoogle(): Promise<AuthUser> {
  try {
    const user = await signInWithGoogle();

    return {
      uid: user.uid,
      name: user.displayName,
      email: user.email,
      photo: user.photoURL,
    };
  } catch (error) {
    console.error("Google login error:", error);

    throw error;
  }
}

// --------------------------------------------------
// 2. USER LOGOUT
// --------------------------------------------------

export async function logoutUser(): Promise<void> {
  try {
    await logout();
  } catch (error) {
    console.error("Logout error:", error);

    throw error;
  }
}

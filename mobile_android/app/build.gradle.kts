/**
 * Module 40: build.gradle.kts (App Level) — Coda Matrix Visual AI
 *
 * Configured for ARM64-v8a (aarch64) deployment, matching the
 * binary compiled by Module 26 (Bootstrap Compiler) for
 * aarch64-linux-android.
 *
 * # JNI Integration
 *
 * The Rust `.so` library is placed in:
 *   app/src/main/jniLibs/arm64-v8a/libcodamatrix.so
 *
 * Gradle automatically packages this into the APK under
 * `lib/arm64-v8a/libcodamatrix.so`, and Android's
 * `System.loadLibrary("codamatrix")` loads it at runtime.
 */

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.coda.matrix"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.coda.matrix"
        minSdk = 26        // Android 8.0 — required for full NDK/Camera2 support
        targetSdk = 34     // Android 14
        versionCode = 40
        versionName = "0.40.0"

        // ═══ ABI Filter — ARM64 Only ═══
        // Module 26 compiles for aarch64-linux-android only.
        // This keeps the APK small (~20 MB Rust + Kotlin) and avoids
        // x86/emulator-only builds.
        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            // Production signing config (configure in signing.properties)
            // signingConfig = signingConfigs.getByName("release")
        }
        debug {
            isMinifyEnabled = false
            isDebuggable = true
            // Allow debug builds on ARM64 devices only
            ndk {
                abiFilters += listOf("arm64-v8a")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        viewBinding = true
        compose = false  // Not using Jetpack Compose yet — classic View system
    }

    // ═══ JNI Libraries ═══
    // Point to the directory where build_apk.sh copies the Rust .so
    sourceSets["main"].jniLibs.srcDirs("src/main/jniLibs")

    // Packaging options — don't compress .so files (loaded directly)
    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}

dependencies {
    // AndroidX Core
    implementation("androidx.core:core-ktx:1.12.0")
    implementation("androidx.appcompat:appcompat:1.6.1")
    implementation("com.google.android.material:material:1.11.0")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")

    // Lifecycle
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.7.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.7.0")

    // Coroutines (for JNI calls on IO dispatcher)
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.7.3")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")

    // Camera2 for Optical Bridge (Module 11)
    implementation("androidx.camera:camera-core:1.3.1")
    implementation("androidx.camera:camera-camera2:1.3.1")
    implementation("androidx.camera:camera-lifecycle:1.3.1")
    implementation("androidx.camera:camera-view:1.3.1")

    // JSON parsing for JNI result strings
    implementation("com.google.code.gson:gson:2.10.1")

    // Testing
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.5.1")
}

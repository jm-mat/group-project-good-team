import {
    Alert,
    Platform,
    Pressable,
    StyleSheet,
    Vibration,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { AnimatedIcon } from '@/components/animated-icon';
import { ThemedText } from '@/components/themed-text';
import { ThemedView } from '@/components/themed-view';
import { WebBadge } from '@/components/web-badge';
import { useEffect, useRef, useState } from 'react';
import {
    BottomTabInset,
    MaxContentWidth,
    Spacing,
} from '@/constants/theme';
import * as Notifications from 'expo-notifications';

const FALL_SERVER_URL = 'http://10.112.33.89:50222';

type AlertSound = {
    label: string;
};

type AlertLatency = {
    eventId: number | null;
    serverTriggeredAt: number | null;
    appDetectedAt: number;
    notificationScheduledAt: number | null;
};

const SOUND_OPTIONS: AlertSound[] = [
    { label: 'Red Alert' },
    { label: 'Metal Gear' },
    { label: 'Old Phone' },
    { label: 'Google Alert' },
    { label: 'Suspicious' },
    { label: 'Emergency' },
    { label: 'Nuclear Bomb' },
];

Notifications.setNotificationHandler({
    handleNotification: async () => ({
        shouldShowBanner: true,
        shouldShowList: true,
        shouldPlaySound: true,
        shouldSetBadge: false,
    }),
});

async function showFallNotification(
    sound: AlertSound
): Promise<number | null> {
    const permission =
        await Notifications.requestPermissionsAsync();

    if (permission.status !== 'granted') {
        console.log(
            'Notification permission was not granted.'
        );
        return null;
    }

    // No Android notification channel is created here.
    // This avoids the Expo Go channel-manager error.
    // Expo Go uses its fallback notification channel.
    await Notifications.scheduleNotificationAsync({
        content: {
            title: 'Fall Warning',
            body: 'A possible fall was detected.',
            sound: 'default',
        },
        trigger: {
            type:
                Notifications.SchedulableTriggerInputTypes
                    .TIME_INTERVAL,
            seconds: 1,
            repeats: false,
        },
    });

    console.log(
        `Fall notification scheduled using ${sound.label}.`
    );

    return Date.now();
}

async function testFallAlert(sound: AlertSound) {
    try {
        await showFallNotification(sound);

        if (Platform.OS !== 'web') {
            Vibration.vibrate([0, 500, 200, 500]);
        }
    } catch (error) {
        console.error('Notification failed:', error);

        Alert.alert(
            'Notification error',
            String(error)
        );
    }
}

export default function HomeScreen() {
    const wasFalling = useRef(false);
    const latestAlert = useRef<AlertLatency | null>(null);

    const [
        selectedSoundIndex,
        setSelectedSoundIndex,
    ] = useState(0);

    const selectedSound =
        SOUND_OPTIONS[selectedSoundIndex];

    const [latencyReport, setLatencyReport] = useState(
        'No alert measured yet.'
    );

    function changeSound() {
        setSelectedSoundIndex(
            (currentIndex) =>
                (currentIndex + 1) % SOUND_OPTIONS.length
        );
    }

    useEffect(() => {
        const subscription =
            Notifications.addNotificationReceivedListener(
                () => {
                    const receivedAt = Date.now();
                    const alert = latestAlert.current;

                    if (!alert) {
                        console.log(
                            'Notification received, but no alert timing record exists.'
                        );
                        return;
                    }

                    const serverToApp = alert.serverTriggeredAt
                        ? alert.appDetectedAt -
                          alert.serverTriggeredAt
                        : null;
                    const appToSchedule =
                        alert.notificationScheduledAt === null
                            ? null
                            : alert.notificationScheduledAt -
                              alert.appDetectedAt;
                    const appToNotification =
                        receivedAt - alert.appDetectedAt;

                    console.log(
                        'MOBILE_NOTIFICATION_LATENCY',
                        JSON.stringify({
                            eventId: alert.eventId,
                            serverToAppMs: serverToApp,
                            appToScheduleMs: appToSchedule,
                            appToNotificationMs:
                                appToNotification,
                            serverToNotificationMs:
                                alert.serverTriggeredAt
                                    ? receivedAt -
                                      alert.serverTriggeredAt
                                    : null,
                        })
                    );

                    setLatencyReport(
                        `Event ${alert.eventId ?? 'unknown'}: ` +
                            `server→app ${serverToApp ?? '?'} ms, ` +
                            `app→notification ${appToNotification} ms`
                    );
                }
            );

        return () => subscription.remove();
    }, []);

    useEffect(() => {
        const checkFallStatus = async () => {
            try {
                const response = await fetch(
                    `${FALL_SERVER_URL}/status`
                );

                if (!response.ok) {
                    throw new Error(
                        `Server returned HTTP ${response.status}`
                    );
                }

                const data = await response.json();
                const appDetectedAt = Date.now();

                console.log(
                    'Fall server response:',
                    data
                );

                // Supports both possible server field names.
                const isFalling = Boolean(
                    data.isFalling ?? data.is_falling
                );

                if (
                    isFalling &&
                    !wasFalling.current
                ) {
                    // Set this before awaiting the notification
                    // so the app does not repeatedly trigger it.
                    wasFalling.current = true;

                    const serverTriggeredAt = Number(
                        data.triggeredAt ??
                            data.triggered_at ??
                            0
                    ) || null;
                    const eventId = Number(
                        data.eventId ?? data.event_id ?? 0
                    ) || null;

                    latestAlert.current = {
                        eventId,
                        serverTriggeredAt,
                        appDetectedAt,
                        notificationScheduledAt: null,
                    };

                    const notificationScheduledAt =
                        await showFallNotification(
                            selectedSound
                        );

                    latestAlert.current.notificationScheduledAt =
                        notificationScheduledAt;

                    const serverToApp = serverTriggeredAt
                        ? appDetectedAt - serverTriggeredAt
                        : null;

                    setLatencyReport(
                        `Event ${eventId ?? 'unknown'}: ` +
                            `server→app ${serverToApp ?? '?'} ms, ` +
                            `notification scheduled`
                    );

                    if (Platform.OS !== 'web') {
                        Vibration.vibrate([
                            0,
                            500,
                            200,
                            500,
                        ]);
                    }
                }

                // Allow another alert after the server
                // clears the current fall state.
                if (!isFalling) {
                    wasFalling.current = false;
                }
            } catch (error) {
                console.log(
                    'Fall server or notification error:',
                    error
                );
            }
        };

        // Check immediately when the screen loads.
        checkFallStatus();

        // Continue checking every second.
        const timer = setInterval(
            checkFallStatus,
            1000
        );

        // Stop polling when the screen is removed.
        return () => {
            clearInterval(timer);
        };
    }, [selectedSound]);

    return (
        <ThemedView style={styles.container}>
            <SafeAreaView style={styles.safeArea}>
                <ThemedView style={styles.heroSection}>
                    <AnimatedIcon />

                    <ThemedText
                        type="title"
                        style={styles.title}
                    >
                        Choose a Notification Sound
                    </ThemedText>

                    <ThemedText style={styles.latencyText}>
                        {latencyReport}
                    </ThemedText>
                </ThemedView>

                {Platform.OS === 'web' && <WebBadge />}

                <Pressable
                    onPress={() =>
                        testFallAlert(selectedSound)
                    }
                    style={({ pressed }) => [
                        styles.button,
                        pressed &&
                            styles.buttonPressed,
                    ]}
                >
                    <ThemedText style={styles.buttonText}>
                        Test: {selectedSound.label}
                    </ThemedText>
                </Pressable>

                <Pressable
                    onPress={changeSound}
                    style={({ pressed }) => [
                        styles.button,
                        pressed &&
                            styles.buttonPressed,
                    ]}
                >
                    <ThemedText style={styles.buttonText}>
                        Change Alert Sound
                    </ThemedText>
                </Pressable>
            </SafeAreaView>
        </ThemedView>
    );
}

const styles = StyleSheet.create({
    container: {
        flex: 1,
        padding: 0,
        justifyContent: 'center',
        flexDirection: 'row',
        alignItems: 'center',
        gap: 14,
        transform: [{ translateY: 80 }],
    },

    safeArea: {
        flex: 1,
        paddingTop: 0,
        paddingHorizontal: Spacing.four,
        alignItems: 'center',
        gap: Spacing.three,
        paddingBottom:
            BottomTabInset + Spacing.three,
        maxWidth: MaxContentWidth,
    },

    heroSection: {
        alignItems: 'center',
        justifyContent: 'center',
        flex: 1,
        paddingHorizontal: Spacing.four,
        gap: Spacing.four,
    },

    title: {
        textAlign: 'center',
        fontSize: 45,
        letterSpacing: 1,
        color: 'white',
        marginTop: 20,
        marginBottom: 30,
    },

    latencyText: {
        color: 'white',
        textAlign: 'center',
        fontSize: 14,
        marginBottom: 12,
    },

    button: {
        backgroundColor: '#0274DF',
        paddingVertical: 12,
        paddingHorizontal: 24,
        borderRadius: 12,
        borderWidth: 1,
        borderColor: 'white',
        minWidth: 180,
        alignItems: 'center',
        marginTop: 0,
        marginBottom: 0,
    },

    buttonPressed: {
        opacity: 0.7,
        transform: [{ scale: 0.95 }],
    },

    buttonText: {
        color: 'white',
    },
});

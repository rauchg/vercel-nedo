type Client = Pick<Navigator, 'userAgent' | 'platform' | 'maxTouchPoints'> & {
  userAgentData?: { platform?: string };
};

export function getDeviceProfile(client: Client) {
  const { userAgent, platform, maxTouchPoints } = client;
  const android = /\bAndroid\b/i.test(userAgent) || client.userAgentData?.platform === 'Android';
  const ios = /iPhone|iPad|iPod/i.test(userAgent) || (platform === 'MacIntel' && maxTouchPoints > 1);
  // Android browsers can advertise AppleWebKit, but don't use Apple's Metal compiler.
  const safari = /AppleWebKit/i.test(userAgent) && !/Chrome|Chromium|Edg|OPR|Firefox/i.test(userAgent);
  const webKit = !android && (ios || safari);
  // Use the lightweight profile across all browsers for faster load and higher FPS.
  return { mobile: true, webKit, reduced: true };
}

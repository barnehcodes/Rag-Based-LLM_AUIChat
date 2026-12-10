import { useEffect, useRef } from 'react';
import { Box, useTheme } from '@mui/material';
import * as THREE from 'three';
import GLOBE from 'vanta/dist/vanta.globe.min';

// Animated globe background (Vanta.js), bundled with the app's own three.js
// instead of loading scripts from a CDN at runtime.
const DynamicBackground = () => {
  const containerRef = useRef(null);
  const isDark = useTheme().palette.mode === 'dark';

  useEffect(() => {
    const effect = GLOBE({
      el: containerRef.current,
      THREE,
      mouseControls: true,
      touchControls: true,
      gyroControls: false,
      minHeight: 200.0,
      minWidth: 200.0,
      scale: 1.0,
      scaleMobile: 1.0,
      color: isDark ? 0xffffff : 0x3333ff,
      backgroundColor: isDark ? 0x32194d : 0xf0f8ff,
      size: 1.0,
      speed: 0.6,
      points: 8.0,
    });
    return () => effect.destroy();
  }, [isDark]);

  return (
    <Box
      ref={containerRef}
      sx={{
        position: 'fixed',
        top: 0,
        left: 0,
        width: '100%',
        height: '100%',
        zIndex: -10, // Lower z-index to make sure it's behind everything
        overflow: 'hidden',
        '&::before': {
          content: '""',
          position: 'absolute',
          top: 0,
          left: 0,
          width: '100%',
          height: '100%',
          zIndex: -9,
          background: isDark ? 'rgba(20, 10, 30, 0.1)' : 'rgba(240, 248, 255, 0.1)',
        }
      }}
    />
  );
};

export default DynamicBackground;

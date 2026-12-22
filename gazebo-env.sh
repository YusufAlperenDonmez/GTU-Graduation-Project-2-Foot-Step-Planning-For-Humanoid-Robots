# Gazebo's relocated Ogre2 library needs an explicit search path on macOS.
case ":${OGRE2_RESOURCE_PATH:-}:" in
    *":$CONDA_PREFIX/lib/OGRE-Next:"*) ;;
    *) export OGRE2_RESOURCE_PATH="$CONDA_PREFIX/lib/OGRE-Next${OGRE2_RESOURCE_PATH:+:$OGRE2_RESOURCE_PATH}" ;;
esac

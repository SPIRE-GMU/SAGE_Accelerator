chmod +x build-for-jetson-drive-igpu-native.sh
sudo ./build-for-jetson-drive-igpu-native.sh
sudo modprobe nvidia-p2p
sudo insmod picoevb-rdma.ko

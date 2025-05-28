import os
import numpy as np


# Color Map of Semantic KITTI
# The color map is based on the Semantic KITTI dataset
color_map={0 : [0, 0, 0],
  1 : [0, 0, 255],
  10: [245, 150, 100],
  11: [245, 230, 100],
  13: [250, 80, 100],
  15: [150, 60, 30],
  16: [255, 10, 10],
  18: [180, 30, 80],
  20: [255, 0, 0],
  30: [30, 30, 255],
  31: [200, 40, 255],
  32: [90, 30, 150],
  40: [255, 0, 255],
  44: [255, 150, 255],
  48: [75, 0, 75],
  49: [75, 0, 175],
  50: [0, 200, 255],
  51: [50, 120, 255],
  52: [0, 150, 255],
  60: [170, 255, 150],
  70: [0, 175, 0],
  71: [0, 60, 135],
  72: [80, 240, 150],
  80: [150, 240, 255],
  81: [0, 0, 255],
  99: [255, 255, 50],
  252: [245, 150, 100],
  256: [255, 0, 0],
  253: [200, 40, 255],
  254: [30, 30, 255],
  255: [90, 30, 150],
  257: [250, 80, 100],
  258: [180, 30, 80],
  259: [255, 0, 0]}


# Semantic KITTI Label Reader
class Semantci_Kitti_Label_reader():
    def __init__(self, base_dir:str="")->None:
        self._basedir=base_dir #   base directory of the Semantic KITTI dataset
        self._seq=None
        self._list_label_file=[].copy()
        self._current_pos=0
        self._current_labels=np.array([],dtype=np.uint32)
        max_label = max(color_map.keys()) + 1
        self.color_array = np.zeros((max_label, 3), dtype=np.uint8)
        for key, color in color_map.items():
            self.color_array[key] = color
        
    # Set the sequence to read labels from
    # seq: str, the sequence name (e.g., "00", "01", etc.)
    # This method will populate the list of label files for the specified sequence.
    def set_sequence(self, seq:str="")->None:
        
        label_paths = os.path.join(self._basedir, "sequences",seq, "labels")
        if os.path.isdir(label_paths):
            print(f"Labels folder {label_paths} exist!")
            self._list_label_file = [os.path.join(dp, f) for dp, dn, fn in os.walk(
                os.path.expanduser(label_paths)) for f in fn]
            self._list_label_file.sort()
                    
        else:
            print(f"Labels folder {label_paths} doesn't exist! Exiting...")
            quit()

    # Get the list of label files
    def __next__(self):
        self._set_label(self._current_pos)
        self._current_pos+=1
        return self._current_labels

    # Reset the current position to the beginning of the label files
    def reset(self):
        self._current_pos=0
    
    # Set the current labels based on the label file at the specified index
    def _set_label(self,num:int)->None:
        label=np.fromfile(self._list_label_file[num], dtype= np.uint32)
        label = label.reshape((-1))
        self._current_labels=label
    
    # Get the current labels or set labels based on the specified index
    def get_label(self,num:int|None=None):
        if num==None:
            return self._current_labels
        else:
            self._set_label(num)
            return self._current_labels

    # Get the semantic ID of the current labels or set labels based on the specified index
    # The semantic ID is the lower 16 bits of the label
    def get_semantic_id(self,num:int|None=None)->np.array	:
        if num==None:
            mask=np.array(np.ones(self._current_labels.shape)*0x000000000000FFFF,dtype=np.uint32)
            #print(f"{mask.shape=},{self._current_labels.shape=}")
            return np.bitwise_and(self._current_labels,mask)
        else:
            self._set_label(num)
            return self.get_semantic_id()

    # Filter the semantic labels based on the specified range
    # If num is None, it will filter labels in the range [40, 100]
    # If num is specified, it will set the labels to that index and then filter
    def filter_semantic_static(self,num:int|None=None)->np.array:
        if num==None:
            labels=self.get_semantic_id()
            filter_labels=(labels>=40) & (labels<=100)
            return filter_labels
        else:
            self._set_label(num)
            return self.filter_semantic_static()
    
    # Get the colors corresponding to the labels
    def get_colors(self,labels:np.array)->np.array:
        return np.take(self.color_array, labels, axis=0)
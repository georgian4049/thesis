# data_utils.py
"""
Utility functions for loading datasets, creating class mappings, and generating few-shot subsets.
"""
import os
import pickle
import collections
import numpy as np
from tqdm import tqdm

import torch
import torchvision
from torch.utils.data import Subset
from torch.utils.data import Subset, Dataset # <-- Add Dataset
from PIL import Image # <-- Add this
from sklearn.model_selection import train_test_split # <-- Add this

# NOTE: The get_dataset_and_mappings function remains the same as in your original script.
# It is large, but its responsibility is singular: to provide data for a given dataset name.
# It is placed here in its entirety.

def get_dataset_and_mappings(dataset_name, preprocess, data_root='data/'):
    """Loads a dataset and its corresponding class names and mappings."""
    print(f"Loading dataset: {dataset_name}...")
    class _SimpleSplitDataset(Dataset):
        def __init__(self, samples, transform):
            self.samples = samples  # List of (image_path, label)
            self.transform = transform

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            path, label = self.samples[idx]
            try:
                image = Image.open(path).convert("RGB")
            except Exception as e:
                print(f"Error loading image {path}: {e}")
                return None, label # Handle potential corrupt images
            
            if self.transform:
                image = self.transform(image)
            return image, label
    
    if dataset_name == 'cifar100':
        dataset_train = torchvision.datasets.CIFAR100(data_root, train=True, download=True, transform=preprocess['train'])
        dataset_test = torchvision.datasets.CIFAR100(data_root, train=False, download=True, transform=preprocess['test'])
        meta = pickle.load(open(os.path.join(data_root, 'cifar-100-python', 'meta'), 'rb'))
        fine_names, coarse_names = meta['fine_label_names'], meta['coarse_label_names']
        fine2coarse_map = {
            0: 4, 1: 1, 2: 14, 3: 8, 4: 0, 5: 6, 6: 7, 7: 7, 8: 18, 9: 3, 10: 3, 11: 14, 12: 9, 13: 18, 14: 7, 15: 11, 16: 3, 17: 9, 18: 7, 19: 11, 20: 6, 21: 11, 22: 5, 23: 10, 24: 7, 25: 6, 26: 13, 27: 15, 28: 3, 29: 15, 30: 0, 31: 11, 32: 1, 33: 10, 34: 12, 35: 14, 36: 16, 37: 9, 38: 11, 39: 5, 40: 5, 41: 19, 42: 8, 43: 8, 44: 15, 45: 13, 46: 14, 47: 17, 48: 18, 49: 10, 50: 16, 51: 4, 52: 17, 53: 4, 54: 2, 55: 0, 56: 17, 57: 4, 58: 18, 59: 17, 60: 10, 61: 3, 62: 2, 63: 12, 64: 12, 65: 16, 66: 12, 67: 1, 68: 9, 69: 19, 70: 2, 71: 10, 72: 0, 73: 1, 74: 16, 75: 12, 76: 9, 77: 13, 78: 15, 79: 13, 80: 16, 81: 19, 82: 2, 83: 4, 84: 6, 85: 19, 86: 5, 87: 5, 88: 8, 89: 19, 90: 18, 91: 1, 92: 2, 93: 15, 94: 6, 95: 0, 96: 17, 97: 8, 98: 14, 99: 13
        }
        fine_to_coarse = {
        'apple': 'fruit_and_vegetables', 'aquarium_fish': 'fish', 'baby': 'people', 'bear': 'large_carnivores',
        'beaver': 'medium_mammals', 'bed': 'household_furniture', 'bee': 'insects', 'beetle': 'insects',
        'bicycle': 'vehicles_1', 'bottle': 'household_items', 'bowl': 'household_items', 'boy': 'people',
        'bridge': 'large_man-made_outdoor_things', 'bus': 'vehicles_1', 'butterfly': 'insects',
        'camel': 'large_omnivores_and_herbivores', 'can': 'household_items', 'castle': 'large_man-made_outdoor_things',
        'caterpillar': 'insects', 'cattle': 'large_omnivores_and_herbivores', 'chair': 'household_furniture',
        'chimpanzee': 'large_omnivores_and_herbivores', 'clock': 'household_items', 'cloud': 'large_natural_outdoor_scenes',
        'cockroach': 'insects', 'couch': 'household_furniture', 'crab': 'aquatic_mammals', 'crocodile': 'reptiles',
        'cup': 'household_items', 'dinosaur': 'reptiles', 'dolphin': 'aquatic_mammals', 'elephant': 'large_omnivores_and_herbivores',
        'flatfish': 'fish', 'forest': 'large_natural_outdoor_scenes', 'fox': 'medium_mammals', 'girl': 'people',
        'hamster': 'small_mammals', 'house': 'large_man-made_outdoor_things', 'kangaroo': 'large_omnivores_and_herbivores',
        'keyboard': 'household_items', 'lamp': 'household_furniture', 'lawn_mower': 'vehicles_2', 'leopard': 'large_carnivores',
        'lion': 'large_carnivores', 'lizard': 'reptiles', 'lobster': 'aquatic_mammals', 'man': 'people',
        'maple_tree': 'trees', 'motorcycle': 'vehicles_1', 'mountain': 'large_natural_outdoor_scenes',
        'mouse': 'small_mammals', 'mushroom': 'fruit_and_vegetables', 'oak_tree': 'trees', 'orange': 'fruit_and_vegetables',
        'orchid': 'flowers', 'otter': 'aquatic_mammals', 'palm_tree': 'trees', 'pear': 'fruit_and_vegetables',
        'pickup_truck': 'vehicles_1', 'pine_tree': 'trees', 'plain': 'large_natural_outdoor_scenes',
        'plate': 'household_items', 'poppy': 'flowers', 'porcupine': 'medium_mammals', 'possum': 'medium_mammals',
        'rabbit': 'small_mammals', 'raccoon': 'medium_mammals', 'ray': 'fish', 'road': 'large_man-made_outdoor_things',
        'rocket': 'vehicles_2', 'rose': 'flowers', 'sea': 'large_natural_outdoor_scenes', 'seal': 'aquatic_mammals',
        'shark': 'fish', 'shrew': 'small_mammals', 'skunk': 'medium_mammals', 'skyscraper': 'large_man-made_outdoor_things',
        'snail': 'insects', 'snake': 'reptiles', 'spider': 'insects', 'squirrel': 'small_mammals',
        'streetcar': 'vehicles_1', 'sunflower': 'flowers', 'sweet_pepper': 'fruit_and_vegetables',
        'table': 'household_furniture', 'tank': 'vehicles_2', 'telephone': 'household_items',
        'television': 'household_furniture', 'tiger': 'large_carnivores', 'tractor': 'vehicles_2',
        'train': 'vehicles_1', 'trout': 'fish', 'tulip': 'flowers', 'turtle': 'reptiles',
        'wardrobe': 'household_furniture', 'whale': 'aquatic_mammals', 'willow_tree': 'trees',
        'wolf': 'large_carnivores', 'woman': 'people', 'worm': 'insects'
    }
        return dataset_train, dataset_test, fine_names, coarse_names, fine2coarse_map, fine_to_coarse

    elif dataset_name == 'eurosat':
        fine_names = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial", "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
        coarse_names = ["Agricultural", "Natural", "Urban", "Other"]
        fine2coarse_map = {0: 0, 1: 1, 2: 1, 3: 3, 4: 2, 5: 0, 6: 0, 7: 2, 8: 1, 9: 1}
        full_dataset = torchvision.datasets.EuroSAT(root=data_root, download=True, transform=preprocess['train'])
        full_dataset.targets = [label for _, label in full_dataset]
        train_size = int(0.8 * len(full_dataset))
        test_size = len(full_dataset) - train_size
        generator = torch.Generator().manual_seed(42)
        train_indices, test_indices = torch.utils.data.random_split(range(len(full_dataset)), [train_size, test_size], generator=generator)
        dataset_train = Subset(full_dataset, train_indices)
        dataset_test = Subset(full_dataset, test_indices)
        dataset_test.dataset.transform = preprocess['test']
        fine_to_coarse = {
        "Annual Crop Land": "Agricultural",
        "Forest": "Natural",
        "Herbaceous Vegetation Land": "Natural",
        "Highway or Road": "Other",
        "Industrial Buildings": "Urban",
        "Pasture Land": "Agricultural",
        "Permanent Crop Land": "Agricultural",
        "Residential Buildings": "Urban",
        "River": "Natural",
        "Sea or Lake": "Natural",
    }
        return dataset_train, dataset_test, fine_names, coarse_names, fine2coarse_map, fine_to_coarse

    elif dataset_name == 'flowers102':
        dataset_train = torchvision.datasets.Flowers102(data_root, split='train', download=True, transform=preprocess['train'])
        dataset_test = torchvision.datasets.Flowers102(data_root, split='test', download=True, transform=preprocess['test'])
        dataset_train.targets = dataset_train._labels
        dataset_test.targets = dataset_test._labels
        
        fine_names = ["pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea", "english marigold", 
                    "tiger lily", "moon orchid", "bird of paradise", "monkshood", "globe thistle", 
                    "snapdragon", "colt's foot", "king protea", "spear thistle", "yellow iris", 
                    "globe-flower", "purple coneflower", "peruvian lily", "balloon flower", "giant white arum lily", 
                    "fire lily", "pincushion flower", "fritillary", "red ginger", "grape hyacinth", 
                    "corn poppy", "prince of wales feathers", "stemless gentian", "artichoke", "sweet william", 
                    "carnation", "garden phlox", "love in the mist", "mexican aster", "alpine sea holly", 
                    "ruby-lipped cattleya", "cape flower", "great masterwort", "siam tulip", "lenten rose", 
                    "barberton daisy", "daffodil", "sword lily", "poinsettia", "bolero deep blue", 
                    "wallflower", "marigold", "buttercup", "oxeye daisy", "common dandelion", 
                    "petunia", "wild pansy", "primula", "sunflower", "pelargonium", 
                    "bishop of llandaff", "gaura", "geranium", "orange dahlia", "pink-yellow dahlia", 
                    "cautleya spicata", "japanese anemone", "black-eyed susan", "silverbush", "californian poppy", 
                    "osteospermum", "spring crocus", "bearded iris", "windflower", "tree poppy", 
                    "gazania", "azalea", "water lily", "rose", "thorn apple", 
                    "morning glory", "passion flower", "lotus", "toad lily", "anthurium", 
                    "frangipani", "clematis", "hibiscus", "columbine", "desert-rose", 
                    "tree mallow", "magnolia", "cyclamen", "watercress", "canna lily", 
                    "hippeastrum", "bee balm", "ball moss", "foxglove", "bougainvillea", 
                    "camellia", "mallow", "mexican petunia", "bromelia", "blanket flower", 
                    "trumpet creeper", "blackberry lily"]
        
        # Improved coarse classes
        coarse_names = ["Orchids", "Lilies", "Daisies", "Roses", "Primroses", 
                    "Buttercups", "Tropical", "Bulbs", "Herbs", "Shrubs"]
        
        # FIXED: No duplicate mappings, all indices 0-101 covered exactly once
        fine2coarse_map = {
            0: 4, 1: 0, 2: 8, 3: 8, 4: 8, 5: 1, 6: 0, 7: 6, 8: 5, 9: 9,
            10: 8, 11: 2, 12: 9, 13: 9, 14: 7, 15: 5, 16: 2, 17: 1, 18: 8, 19: 1,
            20: 1, 21: 8, 22: 1, 23: 6, 24: 7, 25: 8, 26: 8, 27: 5, 28: 8, 29: 8,
            30: 8, 31: 8, 32: 5, 33: 8, 34: 8, 35: 0, 36: 9, 37: 8, 38: 6, 39: 5,
            40: 2, 41: 7, 42: 7, 43: 9, 44: 8, 45: 9, 46: 8, 47: 5, 48: 2, 49: 2,
            50: 8, 51: 8, 52: 4, 53: 8, 54: 8, 55: 8, 56: 5, 57: 5, 58: 8, 59: 8,
            60: 8, 61: 5, 62: 2, 63: 2, 64: 8, 65: 2, 66: 7, 67: 5, 68: 8, 69: 8,
            70: 8, 71: 8, 72: 8, 73: 3, 74: 6, 75: 6, 76: 6, 77: 1, 78: 5, 79: 9,
            80: 6, 81: 9, 82: 4, 83: 9, 84: 9, 85: 9, 86: 8, 87: 8, 88: 7, 89: 7,
            90: 8, 91: 8, 92: 8, 93: 6, 94: 9, 95: 8, 96: 8, 97: 8, 98: 8, 99: 6,
            100: 1, 101: 8
        }
        
        # Verify the mapping
        assert len(fine2coarse_map) == 102, f"Expected 102 mappings, got {len(fine2coarse_map)}"
        assert set(fine2coarse_map.keys()) == set(range(102)), "Missing some fine class indices"
        assert all(0 <= v < len(coarse_names) for v in fine2coarse_map.values()), "Invalid coarse class indices"
        
        fine_to_coarse = {}
        for fine_idx, fine_name in enumerate(fine_names):
            coarse_idx = fine2coarse_map[fine_idx]
            fine_to_coarse[fine_name] = coarse_names[coarse_idx]
        
        return dataset_train, dataset_test, fine_names, coarse_names, fine2coarse_map, fine_to_coarse
        
    elif dataset_name == 'stanford_cars':
        dataset_train = torchvision.datasets.StanfordCars(data_root, split='train', download=True, transform=preprocess['train'])
        dataset_test = torchvision.datasets.StanfordCars(data_root, split='test', download=True, transform=preprocess['test'])
        dataset_train.targets = [label for _, label in dataset_train]
        dataset_test.targets = [label for _, label in dataset_test]
        fine_names = dataset_train.classes
        coarse_names = sorted(list(set([name.split(' ')[0] for name in fine_names])))
        fine2coarse_map = {i: coarse_names.index(name.split(' ')[0]) for i, name in enumerate(fine_names)}
        fine_to_coarse = {fine_name: coarse_names[fine2coarse_map[i]] for i, fine_name in enumerate(fine_names)}
        return dataset_train, dataset_test, fine_names, coarse_names, fine2coarse_map, fine_to_coarse
        
    elif dataset_name == 'food101':
        dataset_train = torchvision.datasets.Food101(data_root, split='train', download=True, transform=preprocess['train'])
        dataset_test = torchvision.datasets.Food101(data_root, split='test', download=True, transform=preprocess['test'])
        dataset_train.targets = [label for _, label in dataset_train]
        dataset_test.targets = [label for _, label in dataset_test]
        fine_names = dataset_train.classes
        
        # Hierarchy from user prompt
        coarse_names = sorted(['appetizer', 'breakfast', 'bread', 'dessert', 'dip', 'meat dish', 'noodle dish', 'pasta', 'pizza', 'poultry dish', 'rice dish', 'salad', 'sandwich', 'seafood dish', 'side dish', 'soup', 'sushi', 'vegetarian dish'])
        
        fine_to_coarse_str_map = {
            'apple_pie': 'dessert', 'baby_back_ribs': 'meat dish', 'baklava': 'dessert', 'beef_carpaccio': 'meat dish', 
            'beef_tartare': 'meat dish', 'beet_salad': 'salad', 'beignets': 'dessert', 'bibimbap': 'rice dish', 
            'bread_pudding': 'dessert', 'breakfast_burrito': 'breakfast', 'bruschetta': 'appetizer', 'caesar_salad': 'salad', 
            'cannoli': 'dessert', 'caprese_salad': 'salad', 'carrot_cake': 'dessert', 'ceviche': 'seafood dish', 
            'cheesecake': 'dessert', 'cheese_plate': 'appetizer', 'chicken_curry': 'poultry dish', 'chicken_quesadilla': 'poultry dish', 
            'chicken_wings': 'poultry dish', 'chocolate_cake': 'dessert', 'chocolate_mousse': 'dessert', 'churros': 'dessert', 
            'clam_chowder': 'soup', 'club_sandwich': 'sandwich', 'crab_cakes': 'seafood dish', 'creme_brulee': 'dessert', 
            'croque_madame': 'sandwich', 'cup_cakes': 'dessert', 'deviled_eggs': 'appetizer', 'donuts': 'dessert', 
            'dumplings': 'appetizer', 'edamame': 'appetizer', 'eggs_benedict': 'breakfast', 'escargots': 'appetizer', 
            'falafel': 'vegetarian dish', 'filet_mignon': 'meat dish', 'fish_and_chips': 'seafood dish', 'foie_gras': 'meat dish', 
            'french_fries': 'side dish', 'french_onion_soup': 'soup', 'french_toast': 'breakfast', 'fried_calamari': 'seafood dish', 
            'fried_rice': 'rice dish', 'frozen_yogurt': 'dessert', 'garlic_bread': 'bread', 'gnocchi': 'pasta', 
            'greek_salad': 'salad', 'grilled_cheese_sandwich': 'sandwich', 'grilled_salmon': 'seafood dish', 'guacamole': 'dip', 
            'gyoza': 'appetizer', 'hamburger': 'sandwich', 'hot_and_sour_soup': 'soup', 'hot_dog': 'sandwich', 
            'huevos_rancheros': 'breakfast', 'hummus': 'dip', 'ice_cream': 'dessert', 'lasagna': 'pasta', 
            'lobster_bisque': 'soup', 'lobster_roll_sandwich': 'sandwich', 'macaroni_and_cheese': 'pasta', 'macarons': 'dessert', 
            'miso_soup': 'soup', 'mussels': 'seafood dish', 'nachos': 'appetizer', 'omelette': 'breakfast', 
            'onion_rings': 'side dish', 'oysters': 'seafood dish', 'pad_thai': 'noodle dish', 'paella': 'rice dish', 
            'pancakes': 'breakfast', 'panna_cotta': 'dessert', 'peking_duck': 'poultry dish', 'pho': 'noodle dish', 
            'pizza': 'pizza', 'pork_chop': 'meat dish', 'poutine': 'side dish', 'prime_rib': 'meat dish', 
            'pulled_pork_sandwich': 'sandwich', 'ramen': 'noodle dish', 'ravioli': 'pasta', 'red_velvet_cake': 'dessert', 
            'risotto': 'rice dish', 'samosa': 'appetizer', 'sashimi': 'seafood dish', 'scallops': 'seafood dish', 
            'seaweed_salad': 'salad', 'shrimp_and_grits': 'seafood dish', 'spaghetti_bolognese': 'pasta', 
            'spaghetti_carbonara': 'pasta', 'spring_rolls': 'appetizer', 'steak': 'meat dish', 'strawberry_shortcake': 'dessert', 
            'sushi': 'sushi', 'tacos': 'sandwich', 'takoyaki': 'appetizer', 'tiramisu': 'dessert', 
            'tuna_tartare': 'seafood dish', 'waffles': 'breakfast'
        }
        
        fine2coarse_map = {}
        fine_to_coarse = {}
        for i, fine_name in enumerate(fine_names):
            coarse_name = fine_to_coarse_str_map.get(fine_name.lower())
            if coarse_name:
                coarse_idx = coarse_names.index(coarse_name)
                fine2coarse_map[i] = coarse_idx
                fine_to_coarse[fine_name] = coarse_name
            else:
                print(f"Warning: No mapping for Food101 class: {fine_name}")
                
        assert len(fine2coarse_map) == 101, f"Expected 101 mappings, got {len(fine2coarse_map)}"
        return dataset_train, dataset_test, fine_names, coarse_names, fine2coarse_map, fine_to_coarse

    elif dataset_name == 'oxford_pets':
        dataset_train = torchvision.datasets.OxfordIIITPet(data_root, split='trainval', download=True, transform=preprocess['train'])
        dataset_test = torchvision.datasets.OxfordIIITPet(data_root, split='test', download=True, transform=preprocess['test'])
        dataset_train.targets = dataset_train._labels
        dataset_test.targets = dataset_test._labels
        fine_names = dataset_train.classes
        coarse_names = ['cat', 'dog']
        fine2coarse_map = {i: 0 if 'cat' in fine_names[i].lower() or fine_names[i] in ['Abyssinian', 'Bengal', 'Birman', 'Bombay', 'British_Shorthair', 'Egyptian_Mau', 'Maine_Coon', 'Persian', 'Ragdoll', 'Russian_Blue', 'Siamese', 'Sphynx'] else 1 for i in range(37)}
        
        # This is the 3-level hierarchy from the example code
        fine_to_coarse = {
        # Short-haired Cats
        'Abyssinian': 'Short-haired Cats',
        'Bengal': 'Short-haired Cats',
        'Bombay': 'Short-haired Cats',
        'Egyptian_Mau': 'Short-haired Cats',
        'Russian_Blue': 'Short-haired Cats',
        'Siamese': 'Short-haired Cats',
        'Sphynx': 'Short-haired Cats',
        
        # Long-haired Cats
        'Birman': 'Long-haired Cats',
        'British_Shorthair': 'Long-haired Cats',
        'Maine_Coon': 'Long-haired Cats',
        'Persian': 'Long-haired Cats',
        'Ragdoll': 'Long-haired Cats',

        # Toy Breeds
        'chihuahua': 'Toy Breeds',
        'havanese': 'Toy Breeds',
        'japanese_chin': 'Toy Breeds',
        'pomeranian': 'Toy Breeds',
        'pug': 'Toy Breeds',
        'yorkshire_terrier': 'Toy Breeds',
        
        # Hounds
        'basset_hound': 'Hounds',
        'beagle': 'Hounds',

        # Working Dogs
        'boxer': 'Working Dogs',
        'great_pyrenees': 'Working Dogs',
        'newfoundland': 'Working Dogs',
        'saint_bernard': 'Working Dogs',
        'samoyed': 'Working Dogs',

        # Terrier Breeds
        'scottish_terrier': 'Terrier Breeds',
        'staffordshire_bull_terrier': 'Terrier Breeds',
        'wheaten_terrier': 'Terrier Breeds',

        # Sporting Dogs
        'english_cocker_spaniel': 'Sporting Dogs',
        'english_setter': 'Sporting Dogs',
        'german_shorthaired': 'Sporting Dogs',
        'leonberger': 'Sporting Dogs',

        # Non-Sporting Dogs
        'american_bulldog': 'Non-Sporting Dogs',
        'american_pit_bull_terrier': 'Non-Sporting Dogs',
        'keeshond': 'Non-Sporting Dogs',
        'miniature_pinscher': 'Non-Sporting Dogs',

        # Herding Dogs
        'shiba_inu': 'Herding Dogs'
    }
        # Note: The returned fine_to_coarse dict uses a *different* coarse hierarchy
        # than the returned coarse_names / fine2coarse_map.
        # This matches the user-provided example code.
        return dataset_train, dataset_test, fine_names, coarse_names, fine2coarse_map, fine_to_coarse

    elif dataset_name == 'dtd':
        dataset_train = torchvision.datasets.DTD(data_root, split='train', download=True, transform=preprocess['train'])
        dataset_test = torchvision.datasets.DTD(data_root, split='test', download=True, transform=preprocess['test'])
        dataset_train.targets = [label for _, label in dataset_train]
        dataset_test.targets = [label for _, label in dataset_test]
        fine_names = dataset_train.classes
        
        # As discussed, hierarchy is based on official attributes.
        # This mapping is derived from those attributes.
        fine_to_coarse_dict = {
            'banded': 'directional', 'blotchy': 'isotropic', 'braided': 'directional', 'bubbly': 'isotropic', 
            'bumpy': 'isotropic', 'chequered': 'grid-based', 'cobwebbed': 'isotropic', 'cracked': 'isotropic',
            'crosshatched': 'grid-based', 'crystalline': 'isotropic', 'dotted': 'grid-based', 'fibrous': 'directional',
            'flecked': 'stochastic', 'freckled': 'stochastic', 'frilly': 'isotropic', 'gauzy': 'isotropic',
            'grid': 'grid-based', 'grooved': 'directional', 'honeycombed': 'grid-based', 'interlaced': 'directional',
            'knitted': 'directional', 'lacelike': 'isotropic', 'lined': 'directional', 'marbled': 'isotropic',
            'matted': 'isotropic', 'meshed': 'grid-based', 'paisley': 'isotropic', 'perforated': 'grid-based',
            'pitted': 'isotropic', 'pleated': 'directional', 'polka-dotted': 'grid-based', 'porous': 'isotropic',
            'potholed': 'isotropic', 'scaly': 'isotropic', 'smeared': 'isotropic', 'spiralled': 'directional',
            'sprinkled': 'stochastic', 'stained': 'stochastic', 'stratified': 'directional', 'striped': 'directional',
            'studded': 'isotropic', 'swirly': 'directional', 'veined': 'directional', 'waffled': 'grid-based',
            'woven': 'directional', 'wrinkled': 'isotropic', 'zigzagged': 'directional'
        }
        
        coarse_names = sorted(list(set(fine_to_coarse_dict.values()))) # ['directional', 'grid-based', 'isotropic', 'stochastic']
        coarse_name_to_idx = {name: i for i, name in enumerate(coarse_names)}

        fine2coarse_map = {}
        for i, fine_name in enumerate(fine_names):
            if fine_name in fine_to_coarse_dict:
                fine2coarse_map[i] = coarse_name_to_idx[fine_to_coarse_dict[fine_name]]
            else:
                print(f"Warning: DTD class '{fine_name}' not in hierarchy.")
    
        return dataset_train, dataset_test, fine_names, coarse_names, fine2coarse_map, fine_to_coarse_dict

    # --- NEW DATASETS BASED ON USER HIERARCHY ---
    
    elif dataset_name in ['caltech101_mid', 'caltech101_coarse']:
        # This path matches your baseline's code
        caltech_path = os.path.join(data_root, 'caltech-101', '101_ObjectCategories')
        
        try:
            # Load the full dataset using ImageFolder
            dataset_full = torchvision.datasets.ImageFolder(caltech_path)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Caltech-101 not found at '{caltech_path}'. "
                f"Please download '101_ObjectCategories.tar.gz' from 'https://data.caltech.edu/vislang/Image_Datasets/Caltech101/', "
                f"extract it, and place the '101_ObjectCategories' folder at that location."
            )
        
        # Get class names and process them like your baseline
        raw_names = dataset_full.classes
        fine_names = [i.lower().strip().replace('_',' ') for i in raw_names]
        
        # Get all samples (image_path, label_idx) and targets for splitting
        all_samples = dataset_full.samples
        all_targets = dataset_full.targets

        # Split using sklearn, matching your baseline (test_size=0.2, random_state=42)
        # We add `stratify` to ensure the class distribution is the same in train/test
        train_samples, test_samples = train_test_split(
            all_samples,
            test_size=0.2,
            random_state=42,
            stratify=all_targets
        )

        # Create our train and test datasets with the *correct* transforms
        dataset_train = _SimpleSplitDataset(train_samples, preprocess['train'])
        dataset_test = _SimpleSplitDataset(test_samples, preprocess['test'])

        # Add .targets attribute, which our create_few_shot_subset function needs
        dataset_train.targets = [s[1] for s in train_samples]
        dataset_test.targets = [s[1] for s in test_samples]
        
        # Now, we just define the correct hierarchy (mid or coarse)
        if dataset_name == 'caltech101_mid':
            coarse_names = sorted([
                'accessories', 'aircraft', 'aquatic_plants', 'architectural_structures', 'audio_equipment', 
                'big_cats', 'birds', 'boats', 'body_parts', 'brass_instruments', 'cars', 'cartoon_characters', 
                'communication_devices', 'computers', 'crustaceans', 'cutting_tools', 'dinosaurs', 'dogs', 
                'echinoderms', 'facial_features', 'firearms', 'fish', 'food', 'fruits', 'furniture', 
                'household_items', 'insects', 'keyboard_instruments', 'lighting', 'mammals', 'marine_life', 
                'mobility_devices', 'mollusks', 'money', 'motor_vehicles', 'music_equipment', 
                'nautical_equipment', 'office_supplies', 'optical_devices', 'photography_equipment', 
                'plants', 'religious_figures', 'religious_items', 'reptiles', 'sports_equipment', 
                'string_instruments', 'symbols', 'tableware', 'tools', 'traffic_signs', 'wind_instruments', 
                'other' # 'other' for BACKGROUND_Google
            ])
            
            fine_to_coarse_str_map = {
                'rooster': 'birds', 'ceiling fan': 'household_items', 'emu': 'birds', 'trilobite': 'marine_life', 
                'nautilus': 'marine_life', 'barrel': 'household_items', 'strawberry': 'fruits', 'kangaroo': 'mammals', 
                'watch': 'accessories', 'scorpion': 'insects', 'leopards': 'big_cats', 'lobster': 'crustaceans', 
                'saxophone': 'wind_instruments', 'electric guitar': 'string_instruments', 'umbrella': 'accessories', 
                'cougar body': 'big_cats', 'octopus': 'mollusks', 'beaver': 'mammals', 'dolphin': 'mammals', 
                'lotus': 'aquatic_plants', 'car side': 'cars', 'elephant': 'mammals', 'stapler': 'office_supplies', 
                'rhino': 'mammals', 'headphone': 'audio_equipment', 'laptop': 'computers', 'bonsai': 'plants', 
                'panda': 'mammals', 'pagoda': 'architectural_structures', 'okapi': 'mammals', 'cup': 'tableware', 
                'cellphone': 'communication_devices', 'accordion': 'wind_instruments', 'stop sign': 'traffic_signs', 
                'euphonium': 'brass_instruments', 'bass': 'string_instruments', 'ferry': 'boats', 
                'dalmatian': 'dogs', 'garfield': 'cartoon_characters', 'buddha': 'religious_figures', 
                'pyramid': 'architectural_structures', 'scissors': 'cutting_tools', 'pizza': 'food', 
                'hedgehog': 'mammals', 'snoopy': 'cartoon_characters', 'camera': 'photography_equipment', 
                'revolver': 'firearms', 'starfish': 'echinoderms', 'menorah': 'religious_items', 'lamp': 'lighting', 
                'flamingo head': 'birds', 'chair': 'furniture', 'crocodile head': 'reptiles', 'platypus': 'mammals', 
                'ketch': 'boats', 'anchor': 'nautical_equipment', 'mayfly': 'insects', 'airplanes': 'aircraft', 
                'crab': 'crustaceans', 'sea horse': 'fish', 'butterfly': 'insects', 'pigeon': 'birds', 
                'joshua tree': 'plants', 'binocular': 'optical_devices', 'gramophone': 'audio_equipment', 
                'gerenuk': 'mammals', 'cougar face': 'big_cats', 'dragonfly': 'insects', 'crayfish': 'crustaceans', 
                'grand piano': 'keyboard_instruments', 'water lilly': 'aquatic_plants', 'inline skate': 'sports_equipment', 
                'llama': 'mammals', 'flamingo': 'birds', 'brain': 'body_parts', 'faces': 'facial_features', 
                'stegosaurus': 'dinosaurs', 'windsor chair': 'furniture', 'cannon': 'firearms', 'yin yang': 'symbols', 
                'ibis': 'birds', 'schooner': 'boats', 'tick': 'insects', 'soccer ball': 'sports_equipment', 
                'wrench': 'tools', 'minaret': 'architectural_structures', 'hawksbill': 'reptiles', 
                'dollar bill': 'money', 'chandelier': 'lighting', 'brontosaurus': 'dinosaurs', 
                'wild cat': 'big_cats', 'ant': 'insects', 'mandolin': 'string_instruments', 
                'motorbikes': 'motor_vehicles', 'wheelchair': 'mobility_devices', 'metronome': 'music_equipment', 
                'crocodile': 'reptiles', 'faces easy': 'facial_features', 'helicopter': 'aircraft', 
                'sunflower': 'plants', 'ewer': 'tableware'
            }
        
        elif dataset_name == 'caltech101_coarse':
            coarse_names = sorted([
                'animals', 'buildings', 'fictional_characters', 'human_anatomy', 'marine_life', 
                'musical_instruments', 'nature', 'objects', 'plants', 'symbols', 'transportation', 'other'
            ])
            
            fine_to_coarse_str_map = {
                'rooster': 'animals', 'ceiling fan': 'objects', 'emu': 'animals', 'trilobite': 'animals', 
                'nautilus': 'animals', 'barrel': 'objects', 'strawberry': 'plants', 'kangaroo': 'animals', 
                'watch': 'objects', 'scorpion': 'animals', 'leopards': 'animals', 'lobster': 'marine_life', 
                'saxophone': 'musical_instruments', 'electric guitar': 'musical_instruments', 'umbrella': 'objects', 
                'cougar body': 'animals', 'octopus': 'marine_life', 'beaver': 'animals', 'dolphin': 'animals', 
                'lotus': 'plants', 'car side': 'transportation', 'elephant': 'animals', 'stapler': 'objects', 
                'rhino': 'animals', 'headphone': 'objects', 'laptop': 'objects', 'bonsai': 'nature', 
                'panda': 'animals', 'pagoda': 'buildings', 'okapi': 'animals', 'cup': 'objects', 
                'cellphone': 'objects', 'accordion': 'musical_instruments', 'stop sign': 'symbols', 
                'euphonium': 'musical_instruments', 'bass': 'musical_instruments', 'ferry': 'transportation', 
                'dalmatian': 'animals', 'garfield': 'fictional_characters', 'buddha': 'symbols', 
                'pyramid': 'buildings', 'scissors': 'objects', 'pizza': 'objects', 'hedgehog': 'animals', 
                'snoopy': 'fictional_characters', 'camera': 'objects', 'revolver': 'objects', 
                'starfish': 'marine_life', 'menorah': 'objects', 'lamp': 'objects', 'flamingo head': 'animals', 
                'chair': 'objects', 'crocodile head': 'animals', 'platypus': 'animals', 'ketch': 'transportation', 
                'anchor': 'objects', 'mayfly': 'animals', 'airplanes': 'transportation', 'crab': 'marine_life', 
                'sea horse': 'marine_life', 'butterfly': 'animals', 'pigeon': 'animals', 'joshua tree': 'nature', 
                'binocular': 'objects', 'gramophone': 'objects', 'gerenuk': 'animals', 'cougar face': 'animals', 
                'dragonfly': 'animals', 'crayfish': 'marine_life', 'grand piano': 'musical_instruments', 
                'water lilly': 'plants', 'inline skate': 'objects', 'llama': 'animals', 'flamingo': 'animals', 
                'brain': 'human_anatomy', 'faces': 'human_anatomy', 'stegosaurus': 'animals', 
                'windsor chair': 'objects', 'cannon': 'objects', 'yin yang': 'symbols', 'ibis': 'animals', 
                'schooner': 'transportation', 'tick': 'animals', 'soccer ball': 'objects', 'wrench': 'objects', 
                'minaret': 'buildings', 'hawksbill': 'animals', 'dollar bill': 'objects', 'chandelier': 'objects', 
                'brontosaurus': 'animals', 'wild cat': 'animals', 'ant': 'animals', 
                'mandolin': 'musical_instruments', 'motorbikes': 'transportation', 'wheelchair': 'objects', 
                'metronome': 'objects', 'crocodile': 'animals', 'faces easy': 'human_anatomy', 
                'helicopter': 'transportation', 'sunflower': 'nature', 'ewer': 'objects'
            }
        
        # Build the final mappings from the string maps
        fine2coarse_map = {}
        fine_to_coarse = {}
        other_idx = coarse_names.index('other')
        fine_name_to_idx = {name: i for i, name in enumerate(fine_names)}

        for fine_name, coarse_name in fine_to_coarse_str_map.items():
            if fine_name in fine_name_to_idx:
                fine_idx = fine_name_to_idx[fine_name]
                coarse_idx = coarse_names.index(coarse_name)
                fine2coarse_map[fine_idx] = coarse_idx
                fine_to_coarse[fine_name] = coarse_name
            
        # Handle classes not in the map (e.g., BACKGROUND_Google)
        for i, fine_name in enumerate(fine_names):
            if i not in fine2coarse_map:
                fine2coarse_map[i] = other_idx
                fine_to_coarse[fine_name] = 'other'
                
        # We need to map the original fine_names from ImageFolder, not the processed ones
        original_fine_to_coarse = {}
        for original_name, processed_name in zip(raw_names, fine_names):
             original_fine_to_coarse[original_name] = fine_to_coarse[processed_name]

        return dataset_train, dataset_test, raw_names, coarse_names, fine2coarse_map, original_fine_to_coarse
    
    elif dataset_name == 'caltech101_coarse':
        dataset_full = torchvision.datasets.Caltech101(data_root, download=True, transform=preprocess['train'])
        dataset_full.targets = [label for _, label in dataset_full]
        train_size = int(0.8 * len(dataset_full))
        test_size = len(dataset_full) - train_size
        generator = torch.Generator().manual_seed(42)
        train_indices, test_indices = torch.utils.data.random_split(range(len(dataset_full)), [train_size, test_size], generator=generator)
        dataset_train = Subset(dataset_full, train_indices)
        dataset_test = Subset(dataset_full, test_indices)
        dataset_test.dataset.transform = preprocess['test']
        fine_names = dataset_full.categories # Has 102 classes
        
        coarse_names = sorted([
            'animals', 'buildings', 'fictional_characters', 'human_anatomy', 'marine_life', 
            'musical_instruments', 'nature', 'objects', 'plants', 'symbols', 'transportation', 'other'
        ])
        
        fine_to_coarse_str_map = {
            'rooster': 'animals', 'ceiling_fan': 'objects', 'emu': 'animals', 'trilobite': 'animals', 
            'nautilus': 'animals', 'barrel': 'objects', 'strawberry': 'plants', 'kangaroo': 'animals', 
            'watch': 'objects', 'scorpion': 'animals', 'leopards': 'animals', 'lobster': 'marine_life', 
            'saxophone': 'musical_instruments', 'electric_guitar': 'musical_instruments', 'umbrella': 'objects', 
            'cougar_body': 'animals', 'octopus': 'marine_life', 'beaver': 'animals', 'dolphin': 'animals', 
            'lotus': 'plants', 'car_side': 'transportation', 'elephant': 'animals', 'stapler': 'objects', 
            'rhino': 'animals', 'headphone': 'objects', 'laptop': 'objects', 'bonsai': 'nature', 
            'panda': 'animals', 'pagoda': 'buildings', 'okapi': 'animals', 'cup': 'objects', 
            'cellphone': 'objects', 'accordion': 'musical_instruments', 'stop_sign': 'symbols', 
            'euphonium': 'musical_instruments', 'bass': 'musical_instruments', 'ferry': 'transportation', 
            'dalmatian': 'animals', 'garfield': 'fictional_characters', 'buddha': 'symbols', 
            'pyramid': 'buildings', 'scissors': 'objects', 'pizza': 'objects', 'hedgehog': 'animals', 
            'snoopy': 'fictional_characters', 'camera': 'objects', 'revolver': 'objects', 
            'starfish': 'marine_life', 'menorah': 'objects', 'lamp': 'objects', 'flamingo_head': 'animals', 
            'chair': 'objects', 'crocodile_head': 'animals', 'platypus': 'animals', 'ketch': 'transportation', 
            'anchor': 'objects', 'mayfly': 'animals', 'airplanes': 'transportation', 'crab': 'marine_life', 
            'sea_horse': 'marine_life', 'butterfly': 'animals', 'pigeon': 'animals', 'joshua_tree': 'nature', 
            'binocular': 'objects', 'gramophone': 'objects', 'gerenuk': 'animals', 'cougar_face': 'animals', 
            'dragonfly': 'animals', 'crayfish': 'marine_life', 'grand_piano': 'musical_instruments', 
            'water_lilly': 'plants', 'inline_skate': 'objects', 'llama': 'animals', 'flamingo': 'animals', 
            'brain': 'human_anatomy', 'faces': 'human_anatomy', 'stegosaurus': 'animals', 
            'windsor_chair': 'objects', 'cannon': 'objects', 'yin_yang': 'symbols', 'ibis': 'animals', 
            'schooner': 'transportation', 'tick': 'animals', 'soccer_ball': 'objects', 'wrench': 'objects', 
            'minaret': 'buildings', 'hawksbill': 'animals', 'dollar_bill': 'objects', 'chandelier': 'objects', 
            'brontosaurus': 'animals', 'wild_cat': 'animals', 'ant': 'animals', 
            'mandolin': 'musical_instruments', 'motorbikes': 'transportation', 'wheelchair': 'objects', 
            'metronome': 'objects', 'crocodile': 'animals', 'faces_easy': 'human_anatomy', 
            'helicopter': 'transportation', 'sunflower': 'nature', 'ewer': 'objects'
        }

        fine2coarse_map = {}
        fine_to_coarse = {}
        other_idx = coarse_names.index('other')

        for i, fine_name in enumerate(fine_names):
            coarse_name = fine_to_coarse_str_map.get(fine_name.lower())
            if coarse_name:
                coarse_idx = coarse_names.index(coarse_name)
                fine2coarse_map[i] = coarse_idx
                fine_to_coarse[fine_name] = coarse_name
            else:
                # Assign 'BACKGROUND_Google' (and any other misses) to 'other'
                fine2coarse_map[i] = other_idx
                fine_to_coarse[fine_name] = 'other'
                
        return dataset_train, dataset_test, fine_names, coarse_names, fine2coarse_map, fine_to_coarse

    elif dataset_name == 'fruits360_mid':
        try:
            train_path = os.path.join(data_root, 'fruits-360-dataset', 'Training')
            test_path = os.path.join(data_root, 'fruits-360-dataset', 'Test')
            dataset_train = torchvision.datasets.ImageFolder(train_path, transform=preprocess['train'])
            dataset_test = torchvision.datasets.ImageFolder(test_path, transform=preprocess['test'])
        except FileNotFoundError:
            raise FileNotFoundError(f"Fruits360 dataset not found. Please download and unzip it to '{data_root}/fruits-360-dataset/'")
            
        fine_names = dataset_train.classes # e.g., 'Apple Braeburn'
        
        coarse_names = sorted([
            'apple', 'apricot', 'avocado', 'banana', 'beetroot', 'blueberry', 'cactus fruit', 'cantaloupe', 
            'carambula', 'cauliflower', 'cherry', 'chestnut', 'clementine', 'cocos', 'corn', 'corn husk', 
            'cucumber', 'dates', 'eggplant', 'fig', 'ginger root', 'granadilla', 'grape', 'grapefruit', 
            'guava', 'hazelnut', 'huckleberry', 'kaki', 'kiwi', 'kohlrabi', 'kumquats', 'lemon', 'limes', 
            'lychee', 'mandarine', 'mango', 'mangostan', 'maracuja', 'melon', 'mulberry', 'nectarine', 
            'nut forest', 'nut pecan', 'onion', 'orange', 'papaya', 'passion fruit', 'peach', 'pear', 
            'pepino', 'pepper', 'physalis', 'pineapple', 'pitahaya', 'plum', 'pomegranate', 'pomelo', 
            'potato', 'quince', 'rambutan', 'raspberry', 'redcurrant', 'salak', 'strawberry', 'tamarillo', 
            'tangelo', 'tomato', 'walnut', 'watermelon'
        ])
        
        fine_to_coarse_str_map = {
            'apple braeburn': 'apple', 'apple crimson snow': 'apple', 'apple golden': 'apple', 
            'apple granny smith': 'apple', 'apple pink lady': 'apple', 'apple red': 'apple', 
            'apple red delicious': 'apple', 'apple red yellow': 'apple', 'apricot': 'apricot', 
            'avocado': 'avocado', 'avocado ripe': 'avocado', 'banana': 'banana', 
            'banana lady finger': 'banana', 'banana red': 'banana', 'beetroot': 'beetroot', 
            'blueberry': 'blueberry', 'cactus fruit': 'cactus fruit', 'cantaloupe': 'cantaloupe', 
            'carambula': 'carambula', 'cauliflower': 'cauliflower', 'cherry': 'cherry', 
            'cherry rainier': 'cherry', 'cherry wax black': 'cherry', 'cherry wax red': 'cherry', 
            'cherry wax yellow': 'cherry', 'chestnut': 'chestnut', 'clementine': 'clementine', 
            'cocos': 'cocos', 'corn': 'corn', 'corn husk': 'corn husk', 'cucumber ripe': 'cucumber', 
            'dates': 'dates', 'eggplant': 'eggplant', 'fig': 'fig', 'ginger root': 'ginger root', 
            'granadilla': 'granadilla', 'grape blue': 'grape', 'grape pink': 'grape', 
            'grape white': 'grape', 'grapefruit pink': 'grapefruit', 'grapefruit white': 'grapefruit', 
            'guava': 'guava', 'hazelnut': 'hazelnut', 'huckleberry': 'huckleberry', 'kaki': 'kaki', 
            'kiwi': 'kiwi', 'kohlrabi': 'kohlrabi', 'kumquats': 'kumquats', 'lemon': 'lemon', 
            'lemon meyer': 'lemon', 'limes': 'limes', 'lychee': 'lychee', 'mandarine': 'mandarine', 
            'mango': 'mango', 'mango red': 'mango', 'mangostan': 'mangostan', 'maracuja': 'maracuja', 
            'melon piel de sapo': 'melon', 'mulberry': 'mulberry', 'nectarine': 'nectarine', 
            'nectarine flat': 'nectarine', 'nut forest': 'nut forest', 'nut pecan': 'nut pecan', 
            'onion red': 'onion', 'onion red peeled': 'onion', 'onion white': 'onion', 'orange': 'orange', 
            'papaya': 'papaya', 'passion fruit': 'passion fruit', 'peach': 'peach', 'peach flat': 'peach', 
            'pear': 'pear', 'pear abate': 'pear', 'pear forelle': 'pear', 'pear kaiser': 'pear', 
            'pear monster': 'pear', 'pear red': 'pear', 'pear stone': 'pear', 'pear williams': 'pear', 
            'pepino': 'pepino', 'pepper green': 'pepper', 'pepper orange': 'pepper', 'pepper red': 'pepper', 
            'pepper yellow': 'pepper', 'physalis': 'physalis', 'physalis with husk': 'physalis', 
            'pineapple': 'pineapple', 'pineapple mini': 'pineapple', 'pitahaya red': 'pitahaya', 
            'plum': 'plum', 'pomegranate': 'pomegranate', 'pomelo sweetie': 'pomelo', 
            'potato red': 'potato', 'potato red washed': 'potato', 'potato sweet': 'potato', 
            'potato white': 'potato', 'quince': 'quince', 'rambutan': 'rambutan', 'raspberry': 'raspberry', 
            'redcurrant': 'redcurrant', 'salak': 'salak', 'strawberry': 'strawberry', 
            'strawberry wedge': 'strawberry', 'tamarillo': 'tamarillo', 'tangelo': 'tangelo', 
            'tomato': 'tomato', 'tomato cherry red': 'tomato', 'tomato heart': 'tomato', 
            'tomato maroon': 'tomato', 'tomato yellow': 'tomato', 'tomato not ripened': 'tomato', 
            'walnut': 'walnut', 'watermelon': 'watermelon'
        }

        fine2coarse_map = {}
        fine_to_coarse = {}
        for i, fine_name in enumerate(fine_names):
            coarse_name = fine_to_coarse_str_map.get(fine_name.lower())
            if coarse_name:
                coarse_idx = coarse_names.index(coarse_name)
                fine2coarse_map[i] = coarse_idx
                fine_to_coarse[fine_name] = coarse_name
            else:
                print(f"Warning: No mapping for Fruits360 class: {fine_name}")
                
        return dataset_train, dataset_test, fine_names, coarse_names, fine2coarse_map, fine_to_coarse
        
    elif dataset_name == 'fruits360_coarse':
        try:
            train_path = os.path.join(data_root, 'fruits-360-dataset', 'Training')
            test_path = os.path.join(data_root, 'fruits-360-dataset', 'Test')
            dataset_train = torchvision.datasets.ImageFolder(train_path, transform=preprocess['train'])
            dataset_test = torchvision.datasets.ImageFolder(test_path, transform=preprocess['test'])
        except FileNotFoundError:
            raise FileNotFoundError(f"Fruits360 dataset not found. Please download and unzip it to '{data_root}/fruits-360-dataset/'")
            
        fine_names = dataset_train.classes # e.g., 'Apple Braeburn'
        
        coarse_names = sorted(['fruit', 'nut', 'spice', 'vegetable'])
        
        fine_to_coarse_str_map = {
            'apple braeburn': 'fruit', 'apple crimson snow': 'fruit', 'apple golden': 'fruit', 
            'apple granny smith': 'fruit', 'apple pink lady': 'fruit', 'apple red': 'fruit', 
            'apple red delicious': 'fruit', 'apple red yellow': 'fruit', 'apricot': 'fruit', 
            'avocado': 'fruit', 'avocado ripe': 'fruit', 'banana': 'fruit', 
            'banana lady finger': 'fruit', 'banana red': 'fruit', 'beetroot': 'vegetable', 
            'blueberry': 'fruit', 'cactus fruit': 'fruit', 'cantaloupe': 'fruit', 
            'carambula': 'fruit', 'cauliflower': 'vegetable', 'cherry': 'fruit', 
            'cherry rainier': 'fruit', 'cherry wax black': 'fruit', 'cherry wax red': 'fruit', 
            'cherry wax yellow': 'fruit', 'chestnut': 'nut', 'clementine': 'fruit', 
            'cocos': 'fruit', 'corn': 'vegetable', 'corn husk': 'vegetable', 'cucumber ripe': 'vegetable', 
            'dates': 'fruit', 'eggplant': 'vegetable', 'fig': 'fruit', 'ginger root': 'spice', 
            'granadilla': 'fruit', 'grape blue': 'fruit', 'grape pink': 'fruit', 
            'grape white': 'fruit', 'grapefruit pink': 'fruit', 'grapefruit white': 'fruit', 
            'guava': 'fruit', 'hazelnut': 'nut', 'huckleberry': 'fruit', 'kaki': 'fruit', 
            'kiwi': 'fruit', 'kohlrabi': 'vegetable', 'kumquats': 'fruit', 'lemon': 'fruit', 
            'lemon meyer': 'fruit', 'limes': 'fruit', 'lychee': 'fruit', 'mandarine': 'fruit', 
            'mango': 'fruit', 'mango red': 'fruit', 'mangostan': 'fruit', 'maracuja': 'fruit', 
            'melon piel de sapo': 'fruit', 'mulberry': 'fruit', 'nectarine': 'fruit', 
            'nectarine flat': 'fruit', 'nut forest': 'nut', 'nut pecan': 'nut', 
            'onion red': 'vegetable', 'onion red peeled': 'vegetable', 'onion white': 'vegetable', 
            'orange': 'fruit', 'papaya': 'fruit', 'passion fruit': 'fruit', 'peach': 'fruit', 
            'peach flat': 'fruit', 'pear': 'fruit', 'pear abate': 'fruit', 'pear forelle': 'fruit', 
            'pear kaiser': 'fruit', 'pear monster': 'fruit', 'pear red': 'fruit', 
            'pear stone': 'fruit', 'pear williams': 'fruit', 'pepino': 'fruit', 
            'pepper green': 'vegetable', 'pepper orange': 'vegetable', 'pepper red': 'vegetable', 
            'pepper yellow': 'vegetable', 'physalis': 'fruit', 'physalis with husk': 'fruit', 
            'pineapple': 'fruit', 'pineapple mini': 'fruit', 'pitahaya red': 'fruit', 
            'plum': 'fruit', 'pomegranate': 'fruit', 'pomelo sweetie': 'fruit', 
            'potato red': 'vegetable', 'potato red washed': 'vegetable', 'potato sweet': 'vegetable', 
            'potato white': 'vegetable', 'quince': 'fruit', 'rambutan': 'fruit', 'raspberry': 'fruit', 
            'redcurrant': 'fruit', 'salak': 'fruit', 'strawberry': 'fruit', 
            'strawberry wedge': 'fruit', 'tamarillo': 'fruit', 'tangelo': 'fruit', 
            'tomato': 'vegetable', 'tomato cherry red': 'vegetable', 'tomato heart': 'vegetable', 
            'tomato maroon': 'vegetable', 'tomato yellow': 'vegetable', 'tomato not ripened': 'vegetable', 
            'walnut': 'nut', 'watermelon': 'fruit'
        }

        fine2coarse_map = {}
        fine_to_coarse = {}
        for i, fine_name in enumerate(fine_names):
            coarse_name = fine_to_coarse_str_map.get(fine_name.lower())
            if coarse_name:
                coarse_idx = coarse_names.index(coarse_name)
                fine2coarse_map[i] = coarse_idx
                fine_to_coarse[fine_name] = coarse_name
            else:
                print(f"Warning: No mapping for Fruits360 class: {fine_name}")
                
        return dataset_train, dataset_test, fine_names, coarse_names, fine2coarse_map, fine_to_coarse
        
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

def create_few_shot_subset(full_dataset, shots):
    """Creates a balanced, few-shot subset of a dataset."""
    if shots <= 0: 
        print("Using the full training dataset.")
        return full_dataset
        
    print(f"Creating a few-shot subset with {shots} examples per class...")
    try: 
        targets = np.array(full_dataset.targets)
    except AttributeError:
        # Handle datasets like EuroSAT loaded into a Subset
        if isinstance(full_dataset, Subset):
            targets = np.array([full_dataset.dataset.targets[i] for i in full_dataset.indices])
        else:
            targets = np.array([label for _, label in tqdm(full_dataset, desc="Fetching labels for subset")])
            
    class_indices = collections.defaultdict(list)
    for i, target in enumerate(targets):
        class_indices[target].append(i)
        
    subset_indices = []
    for target_class in sorted(class_indices.keys()):
        indices = class_indices[target_class]
        np.random.shuffle(indices)
        subset_indices.extend(indices[:shots])

    print(f"Few-shot subset created with {len(subset_indices)} samples.")
    return Subset(full_dataset, subset_indices)
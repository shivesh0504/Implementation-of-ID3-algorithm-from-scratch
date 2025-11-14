# ID3 from scratch - Python 3
from collections import Counter, defaultdict
import math
import copy

def entropy(labels):
    total = len(labels)
    if total == 0:
        return 0.0
    counts = Counter(labels)
    ent = 0.0
    for c in counts.values():
        p = c / total
        ent -= p * math.log2(p)
    return ent

def majority_class(labels):
    if not labels:
        return None
    return Counter(labels).most_common(1)[0][0]

def partition_categorical(rows, attr):
    parts = defaultdict(list)
    for r in rows:
        parts[r[attr]].append(r)
    return parts

def partition_numeric(rows, attr, threshold):
    left = [r for r in rows if r[attr] <= threshold]
    right = [r for r in rows if r[attr] > threshold]
    return {"<={}".format(threshold): left, ">{}".format(threshold): right}

def info_gain_categorical(rows, attr, label_name):
    base_ent = entropy([r[label_name] for r in rows])
    parts = partition_categorical(rows, attr)
    total = len(rows)
    rem = 0.0
    for subset in parts.values():
        rem += (len(subset)/total) * entropy([r[label_name] for r in subset])
    return base_ent - rem

def best_numeric_split(rows, attr, label_name):
    # generate candidate thresholds using sorted unique values midpoints
    vals = sorted({r[attr] for r in rows})
    if len(vals) <= 1:
        return None, -1  # no split possible
    thresholds = [(vals[i] + vals[i+1]) / 2.0 for i in range(len(vals)-1)]
    best_gain = -1
    best_thresh = None
    base_ent = entropy([r[label_name] for r in rows])
    total = len(rows)
    for t in thresholds:
        left = [r for r in rows if r[attr] <= t]
        right = [r for r in rows if r[attr] > t]
        if not left or not right:
            continue
        rem = (len(left)/total) * entropy([r[label_name] for r in left]) + \
              (len(right)/total) * entropy([r[label_name] for r in right])
        gain = base_ent - rem
        if gain > best_gain:
            best_gain = gain
            best_thresh = t
    return best_thresh, best_gain

def is_numeric_column(rows, attr):
    for r in rows:
        v = r[attr]
        if v is None:
            continue
        return isinstance(v, (int, float))
    return False

class DecisionNode:
    def __init__(self, attribute=None, threshold=None, children=None, leaf_class=None):
        self.attribute = attribute
        self.threshold = threshold
        self.children = children if children is not None else {}
        self.leaf_class = leaf_class

    def is_leaf(self):
        return self.leaf_class is not None

def id3_build(rows, attributes, label_name, max_depth=None, min_samples_split=2, depth=0):
    labels = [r[label_name] for r in rows]
    # stopping: pure or too small
    if len(set(labels)) == 1:
        return DecisionNode(leaf_class=labels[0])
    if not attributes or (max_depth is not None and depth >= max_depth) or len(rows) < min_samples_split:
        return DecisionNode(leaf_class=majority_class(labels))

    best_attr = None
    best_info_gain = -1
    best_threshold = None
    best_is_numeric = False

    # find best attribute
    for attr in attributes:
        if is_numeric_column(rows, attr):
            thresh, gain = best_numeric_split(rows, attr, label_name)
            if gain is None:
                gain = -1
            if gain > best_info_gain:
                best_attr = attr
                best_info_gain = gain
                best_threshold = thresh
                best_is_numeric = True
        else:
            gain = info_gain_categorical(rows, attr, label_name)
            if gain > best_info_gain:
                best_attr = attr
                best_info_gain = gain
                best_threshold = None
                best_is_numeric = False

    if best_attr is None or best_info_gain <= 0:
        # no useful attribute found
        return DecisionNode(leaf_class=majority_class(labels))

    node = DecisionNode(attribute=best_attr, threshold=best_threshold)
    # split rows and recurse
    if best_is_numeric:
        left = [r for r in rows if r[best_attr] <= best_threshold]
        right = [r for r in rows if r[best_attr] > best_threshold]
        # Left child
        if left:
            node.children["<=" + str(best_threshold)] = id3_build(
                left, [a for a in attributes if a != best_attr], label_name,
                max_depth, min_samples_split, depth+1
            )
        else:
            node.children["<=" + str(best_threshold)] = DecisionNode(leaf_class=majority_class(labels))
        # Right child
        if right:
            node.children[">" + str(best_threshold)] = id3_build(
                right, [a for a in attributes if a != best_attr], label_name,
                max_depth, min_samples_split, depth+1
            )
        else:
            node.children[">" + str(best_threshold)] = DecisionNode(leaf_class=majority_class(labels))
    else:
        parts = partition_categorical(rows, best_attr)
        for attr_val, subset in parts.items():
            if not subset:
                node.children[attr_val] = DecisionNode(leaf_class=majority_class(labels))
            else:
                node.children[attr_val] = id3_build(
                    subset, [a for a in attributes if a != best_attr], label_name,
                    max_depth, min_samples_split, depth+1
                )
    return node

def id3_predict(node, sample):
    if node.is_leaf():
        return node.leaf_class
    attr = node.attribute
    if node.threshold is not None:
        # numeric split
        key_left = "<=" + str(node.threshold)
        key_right = ">" + str(node.threshold)
        try:
            val = sample[attr]
        except KeyError:
            return None
        if val <= node.threshold:
            child = node.children.get(key_left)
        else:
            child = node.children.get(key_right)
    else:
        val = sample.get(attr)
        child = node.children.get(val)
        if child is None:
            # fallback: majority child
            # choose child with max samples is not stored; so pick first child or majority fallback
            # we'll fallback to majority across child leaves
            # For simplicity, return None or fallback to a child
            child = next(iter(node.children.values()))
    return id3_predict(child, sample)

def print_tree(node, indent=""):
    if node.is_leaf():
        print(indent + "--> Leaf:", node.leaf_class)
        return
    if node.threshold is not None:
        print(indent + f"[{node.attribute} <= {node.threshold}?]")
    else:
        print(indent + f"[{node.attribute} ?]")
    for branch, child in node.children.items():
        print(indent + " -> " + str(branch))
        print_tree(child, indent + "    ")

# Example usage with PlayTennis-like small dataset
if __name__ == "__main__":
    # Toy dataset: each row is a dict; label is 'Play'
    rows = [
        {"Outlook": "Sunny", "Temp": 85, "Humidity": 85, "Wind": "Weak", "Play": "No"},
        {"Outlook": "Sunny", "Temp": 80, "Humidity": 90, "Wind": "Strong", "Play": "No"},
        {"Outlook": "Overcast", "Temp": 83, "Humidity": 78, "Wind": "Weak", "Play": "Yes"},
        {"Outlook": "Rain", "Temp": 70, "Humidity": 96, "Wind": "Weak", "Play": "Yes"},
        {"Outlook": "Rain", "Temp": 68, "Humidity": 80, "Wind": "Weak", "Play": "Yes"},
        {"Outlook": "Rain", "Temp": 65, "Humidity": 70, "Wind": "Strong", "Play": "No"},
        {"Outlook": "Overcast", "Temp": 64, "Humidity": 65, "Wind": "Strong", "Play": "Yes"},
        {"Outlook": "Sunny", "Temp": 72, "Humidity": 95, "Wind": "Weak", "Play": "No"},
        {"Outlook": "Sunny", "Temp": 69, "Humidity": 70, "Wind": "Weak", "Play": "Yes"},
        {"Outlook": "Rain", "Temp": 75, "Humidity": 80, "Wind": "Weak", "Play": "Yes"},
        {"Outlook": "Sunny", "Temp": 75, "Humidity": 70, "Wind": "Strong", "Play": "Yes"},
        {"Outlook": "Overcast", "Temp": 72, "Humidity": 90, "Wind": "Strong", "Play": "Yes"},
        {"Outlook": "Overcast", "Temp": 81, "Humidity": 75, "Wind": "Weak", "Play": "Yes"},
        {"Outlook": "Rain", "Temp": 71, "Humidity": 80, "Wind": "Strong", "Play": "No"}
    ]

    attributes = ["Outlook", "Temp", "Humidity", "Wind"]
    tree = id3_build(rows, attributes, label_name="Play", max_depth=5)
    print_tree(tree)

    test = {"Outlook": "Sunny", "Temp": 66, "Humidity": 90, "Wind": "Strong"}
    print("Prediction for", test, "->", id3_predict(tree, test))

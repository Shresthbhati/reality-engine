import sys
sys.path.insert(0, '.')

from apps.api.jobs import _uniform_image_size
from types import SimpleNamespace as NS

ev = lambda w, h: NS(metadata_json={"image_facts": {"width": w, "height": h}})

# Test 1: same size -> return tuple
result1 = _uniform_image_size([ev(960, 720), ev(960, 720)])
assert result1 == (960, 720), f"Expected (960, 720), got {result1}"
print(f"Test 1 PASSED: same size -> {result1}")

# Test 2: mixed sizes -> None
result2 = _uniform_image_size([ev(960, 720), ev(1920, 1080)])
assert result2 is None, f"Expected None, got {result2}"
print(f"Test 2 PASSED: mixed sizes -> {result2}")

# Test 3: one unknown -> None
result3 = _uniform_image_size([NS(metadata_json={}), ev(960, 720)])
assert result3 is None, f"Expected None, got {result3}"
print(f"Test 3 PASSED: one unknown -> {result3}")

# Test 4: empty list -> None
result4 = _uniform_image_size([])
assert result4 is None, f"Expected None, got {result4}"
print(f"Test 4 PASSED: empty list -> {result4}")

# Test 5: boolean dimensions -> None
result5 = _uniform_image_size([ev(True, 720)])
assert result5 is None, f"Expected None, got {result5}"
print(f"Test 5 PASSED: boolean -> {result5}")

# Test 6: non-positive dimensions -> None
result6 = _uniform_image_size([ev(0, 720)])
assert result6 is None, f"Expected None, got {result6}"
print(f"Test 6 PASSED: non-positive -> {result6}")

result7 = _uniform_image_size([ev(960, 0)])
assert result7 is None, f"Expected None, got {result7}"
print(f"Test 7 PASSED: non-positive height -> {result7}")

# Test 8: None metadata -> None
result8 = _uniform_image_size([NS(metadata_json=None)])
assert result8 is None, f"Expected None, got {result8}"
print(f"Test 8 PASSED: None metadata -> {result8}")

print("\nAll tests passed!")

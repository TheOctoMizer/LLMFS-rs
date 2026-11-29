struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

impl Tensor {
    fn compute_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        strides
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let size = shape.iter().product();
        let strides = Self::compute_strides(&shape);
        Self {
            data: vec![0.0; size],
            shape,
            strides,
        }
    }

    pub fn ones(shape: Vec<usize>) -> Self {
        let size = shape.iter().product();
        let strides = Self::compute_strides(&shape);
        Self {
            data: vec![1.0; size],
            shape,
            strides,
        }
    }

    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let size = shape.iter().product();
        let strides = Self::compute_strides(&shape);
        assert_eq!(data.len(), size, "Data length does not match shape");
        Self {
            data,
            shape,
            strides,
        }
    }

    fn flat_index(&self, indices: &[usize]) -> usize {
        assert_eq!(
            indices.len(),
            self.shape.len(),
            "Indices length does not match tensor rank"
        );
        let mut index: usize = 0;
        for (i, &idx) in indices.iter().enumerate() {
            assert!(idx < self.shape[i], "Index out of bounds");
            index += idx * self.strides[i];
        }
        index
    }

    pub fn get(&self, indices: &[usize]) -> f32 {
        let index: usize = self.flat_index(indices);
        self.data[index]
    }

    pub fn set(&mut self, indices: &[usize], value: f32) {
        let index: usize = self.flat_index(indices);
        self.data[index] = value;
    }
}

fn main() {
    println!("Hello, world!");
}

#[cfg(test)]
mod tests {
    use super::*;

    // Testing for Tensor creation and basic functionality
    #[test]
    fn test_zeros() {
        let tensor: Tensor = Tensor::zeros(vec![2, 3]);
        assert_eq!(tensor.data.len(), 6);
        assert_eq!(tensor.get(&[1, 2]), 0.0);
    }

    #[test]
    fn test_ones() {
        let tensor: Tensor = Tensor::ones(vec![2, 3]);
        assert_eq!(tensor.data.len(), 6);
        assert_eq!(tensor.get(&[1, 2]), 1.0);
    }

    #[test]
    fn test_from_vec_strides() {
        // 2x3 matrix:
        // [1.0, 2.0, 3.0]
        // [4.0, 5.0, 6.0]
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let shape: Vec<usize> = vec![2, 3];
        let tensor: Tensor = Tensor::from_vec(data, shape);
        assert_eq!(tensor.get(&[0, 0]), 1.0);
        assert_eq!(tensor.get(&[0, 1]), 2.0);
        assert_eq!(tensor.get(&[0, 2]), 3.0);
        assert_eq!(tensor.get(&[1, 0]), 4.0);
        assert_eq!(tensor.get(&[1, 1]), 5.0);
        assert_eq!(tensor.get(&[1, 2]), 6.0);
    }

    #[test]
    fn test_set() {
        let mut tensor: Tensor = Tensor::zeros(vec![2, 3]);
        tensor.set(&[1, 2], 97.0);

        assert_eq!(tensor.get(&[1, 2]), 97.0);
        assert_eq!(tensor.get(&[1, 0]), 0.0);
    }

    // Catch bad inputs
    #[test]
    #[should_panic(expected = "Data length does not match shape")]
    fn test_data_length_mismatch() {
        let data: Vec<f32> = vec![];
        let shape: Vec<usize> = vec![2, 3];
        Tensor::from_vec(data, shape);
    }

    #[test]
    #[should_panic(expected = "Index out of bounds")]
    fn test_index_out_of_bounds() {
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let shape: Vec<usize> = vec![2, 3];
        let tensor: Tensor = Tensor::from_vec(data, shape);
        tensor.get(&[0, 4]);
    }

    #[test]
    fn test_scalar_tensor() {
        let tensor: Tensor = Tensor::from_vec(vec![5.0], vec![]);
        assert_eq!(tensor.get(&[]), 5.0);
    }

    #[test]
    #[should_panic(expected = "Indices length does not match tensor rank")]
    fn test_rank_mismatch() {
        let tensor: Tensor = Tensor::zeros(vec![2, 3]);
        tensor.get(&[0]);
    }

    #[test]
fn test_3d_strides() {
    let data: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let t = Tensor::from_vec(data, vec![2, 3, 4]);
    // Index [1, 2, 3] = 1*(12) + 2*(4) + 3*(1) = 23.0
    assert_eq!(t.get(&[1, 2, 3]), 23.0);
}

}

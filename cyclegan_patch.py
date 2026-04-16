from __future__ import absolute_import
from __future__ import division
from __future__ import print_function


import os
import time
from absl import app
from absl import flags


import tensorflow as tf
import matplotlib
matplotlib.use('agg')
from matplotlib import pyplot as plt
import scipy.io as sio
import numpy as np

FLAGS = flags.FLAGS

flags.DEFINE_integer('buffer_size', 10000, 'Shuffle buffer size')
flags.DEFINE_integer('batch_size', 16, 'Batch Size')
flags.DEFINE_integer('epochs', 300, 'Number of epochs')
flags.DEFINE_string('path', None, 'Path to the data folder')
flags.DEFINE_boolean('enable_function', True, 'Enable Function?')


""" Updates:

crop the input image into 64*64 (11/15/2020)

 """

IMG_WIDTH = 256
IMG_HEIGHT = 256
AUTOTUNE = tf.data.experimental.AUTOTUNE


def load(image_file):
  """Loads the image and generates input and target image.

  Args:
    image_file: .jpeg file

  Returns:
    Input image, target image
  """
  #image = tf.io.read_file(image_file)
  #image = tf.image.decode_jpeg(image)
  image=sio.loadmat(image_file)
  image=image['data']
  #image=tf.expand_dims(image,-1)
  w = tf.shape(image)[1]

  w = w // 2
  #CT is modifed to be from -1000 to 3000
  real_image = image[:, :w]
  real_image[real_image < -1000] = -1000
  real_image[real_image > 3000] = 3000
  real_image=real_image + 1000
  #MRI is modifed to be from 0 to 3000 HU
  input_image = image[:, w:]
  input_image = input_image / 10
  input_image[input_image > 3500] = 3500

  input_image = tf.cast(input_image, tf.float32)
  real_image = tf.cast(real_image, tf.float32)

  return input_image, real_image


def resize(input_image, real_image, height, width):
  input_image = tf.image.resize(input_image, [height, width],
                                method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)
  real_image = tf.image.resize(real_image, [height, width],
                               method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)

  return input_image, real_image


def random_crop(input_image, real_image):
  stacked_image = tf.stack([input_image, real_image], axis=0)
  cropped_image = tf.image.random_crop(
      stacked_image, size=[2, IMG_HEIGHT, IMG_WIDTH])

  return cropped_image[0], cropped_image[1]


def normalize(input_image, real_image):
    
  Max_MRI= np.max(input_image)
  Min_MRI= np.min(input_image)
  Max_CT = np.max(real_image)
  Min_CT = np.min(real_image)
  if Max_CT == 0:
    real_image = real_image
  else:
    real_image=(real_image-Min_CT) / (Max_CT-Min_CT)

  if Max_MRI == 0:
    input_image = input_image
  else:
    input_image=(input_image-Min_MRI) / (Max_MRI-Min_MRI)
  
  input_image=tf.expand_dims(input_image,-1)
  real_image=tf.expand_dims(real_image,-1)  

  #image=tf.expand_dims(image,-1)
  
    #input_image=(((input_image-min(input_image)) / (max(input_image)-min(input_image))
                                               
  #real_image=(((real_image-min(real_image)) / (max(real_image)-min(real_image)))
   #input_image = (input_image / 127.5) - 1
   #real_image = (real_image / 127.5) - 1

  return input_image, real_image


@tf.function
def random_jitter(input_image, real_image):
  """Random jittering.

  Resizes to 286 x 286 and then randomly crops to IMG_HEIGHT x IMG_WIDTH.

  Args:
    input_image: Input Image
    real_image: Real Image

  Returns:
    Input Image, real image
  """
  # resizing to 286 x 286 x 3
  input_image, real_image = resize(input_image, real_image, 256, 256)

  # randomly cropping to 256 x 256 x 3
  input_image, real_image = random_crop(input_image, real_image)

  if tf.random.uniform(()) > 0.5:
    # random mirroring
    input_image = tf.image.flip_left_right(input_image)
    real_image = tf.image.flip_left_right(real_image)

  return input_image, real_image


def load_image_train(image_file):
  #image_file = tf.as_string(image_file)
  image_file=image_file.numpy()
  input_image, real_image = load(image_file)
  input_image, real_image = random_crop(input_image, real_image)
  input_image, real_image = normalize(input_image, real_image)

  return input_image, real_image


def load_image_test(image_file):
  #image_file = tf.as_string(image_file)
  image_file=image_file.numpy()  
  input_image, real_image = load(image_file)
  input_image, real_image = random_crop(input_image, real_image)
                                    
  input_image, real_image = normalize(input_image, real_image)

  return input_image, real_image


def create_dataset(path_to_train_images, path_to_test_images, buffer_size,
                   batch_size):
  """Creates a tf.data Dataset.

  Args:
    path_to_train_images: Path to train images folder.
    path_to_test_images: Path to test images folder.
    buffer_size: Shuffle buffer size.
    batch_size: Batch size

  Returns:
    train dataset, test dataset
  """
  """
  Input Pipline 
  """
  train_dataset = tf.data.Dataset.list_files(path_to_train_images)
  train_dataset = train_dataset.shuffle(buffer_size)
  train_dataset=train_dataset.map(lambda x: tf.py_function(load_image_train, [x], [tf.float32, tf.float32]))
  #train_dataset = train_dataset.map(
  #    load_image_train, num_parallel_calls=AUTOTUNE)
  train_dataset = train_dataset.batch(batch_size)

  test_dataset = tf.data.Dataset.list_files(path_to_test_images)
  test_dataset=test_dataset.map(lambda x: tf.py_function(load_image_test, [x], [tf.float32, tf.float32]))
  #test_dataset=test_dataset.map(lambda x: tf.py_function(load_image_test, [x], [tf.int16 tf.int16]))  
  #test_dataset = test_dataset.map(
  #    load_image_test, num_parallel_calls=AUTOTUNE)
  test_dataset = test_dataset.batch(batch_size)

  return train_dataset, test_dataset


class InstanceNormalization(tf.keras.layers.Layer):
  """Instance Normalization Layer (https://arxiv.org/abs/1607.08022)."""

  def __init__(self, epsilon=1e-5):
    super(InstanceNormalization, self).__init__()
    self.epsilon = epsilon

  def build(self, input_shape):
    self.scale = self.add_weight(
        name='scale',
        shape=input_shape[-1:],
        initializer=tf.random_normal_initializer(1., 0.02),
        trainable=True)

    self.offset = self.add_weight(
        name='offset',
        shape=input_shape[-1:],
        initializer='zeros',
        trainable=True)

  def call(self, x):
    mean, variance = tf.nn.moments(x, axes=[1, 2], keepdims=True)
    inv = tf.math.rsqrt(variance + self.epsilon)
    normalized = (x - mean) * inv
    return self.scale * normalized + self.offset


def downsample(filters, size, norm_type='batchnorm', apply_norm=True):
  """Downsamples an input.

  Conv2D => Batchnorm => LeakyRelu

  Args:
    filters: number of filters
    size: filter size
    norm_type: Normalization type; either 'batchnorm' or 'instancenorm'.
    apply_norm: If True, adds the batchnorm layer

  Returns:
    Downsample Sequential Model
  """
  initializer = tf.random_normal_initializer(0., 0.02)

  result = tf.keras.Sequential()
  result.add(
      tf.keras.layers.Conv2D(filters, size, strides=2, padding='same',
                             kernel_initializer=initializer, use_bias=False))

  if apply_norm:
    if norm_type.lower() == 'batchnorm':
      result.add(tf.keras.layers.BatchNormalization())
    elif norm_type.lower() == 'instancenorm':
      result.add(InstanceNormalization())

  result.add(tf.keras.layers.LeakyReLU())

  return result


def upsample(filters, size, norm_type='batchnorm', apply_dropout=False):
  """Upsamples an input.

  Conv2DTranspose => Batchnorm => Dropout => Relu

  Args:
    filters: number of filters
    size: filter size
    norm_type: Normalization type; either 'batchnorm' or 'instancenorm'.
    apply_dropout: If True, adds the dropout layer

  Returns:
    Upsample Sequential Model
  """

  initializer = tf.random_normal_initializer(0., 0.02)

  result = tf.keras.Sequential()
  result.add(
      tf.keras.layers.Conv2DTranspose(filters, size, strides=2,
                                      padding='same',
                                      kernel_initializer=initializer,
                                      use_bias=False))

  if norm_type.lower() == 'batchnorm':
    result.add(tf.keras.layers.BatchNormalization())
  elif norm_type.lower() == 'instancenorm':
    result.add(InstanceNormalization())

  if apply_dropout:
    result.add(tf.keras.layers.Dropout(0.5))

  result.add(tf.keras.layers.ReLU())

  return result


def unet_generator(output_channels, norm_type='batchnorm'):
  """Modified u-net generator model (https://arxiv.org/abs/1611.07004).

  Args:
    output_channels: Output channels
    norm_type: Type of normalization. Either 'batchnorm' or 'instancenorm'.

  Returns:
    Generator model
  """

  down_stack = [
      downsample(128, 4, norm_type, apply_norm=False),  # (bs, 32, 32, 128) 
      downsample(256, 4, norm_type),  # (bs, 16, 16, 256)
      downsample(512, 4, norm_type),  # (bs, 8, 8, 512)
      downsample(512, 4, norm_type),  # (bs, 16, 16, 512)
      #downsample(512, 4, norm_type),  # (bs, 8, 8, 512)
      #downsample(512, 4, norm_type),  # (bs, 4, 4, 512)
      #downsample(512, 4, norm_type),  # (bs, 2, 2, 512)
      #downsample(512, 4, norm_type),  # (bs, 1, 1, 512)
  ]

  up_stack = [
      upsample(512, 4, norm_type, apply_dropout=True),  # (bs, 16, 16, 512)
      upsample(256, 4, norm_type),  # (bs, 32,32, 256)
      upsample(128, 4, norm_type),  # (bs, 8, 8, 1024)
      #upsample(512, 4, norm_type),  # (bs, 16, 16, 1024)
      #upsample(256, 4, norm_type),  # (bs, 32, 32, 512)
      #upsample(128, 4, norm_type),  # (bs, 64, 64, 256)
      #upsample(64, 4, norm_type),  # (bs, 128, 128, 128)
  ]

  initializer = tf.random_normal_initializer(0., 0.02)
  last = tf.keras.layers.Conv2DTranspose(
      output_channels, 4, strides=2,
      padding='same', kernel_initializer=initializer,
      activation='tanh')  # (bs, 256, 256, 3)

  concat = tf.keras.layers.Concatenate()

  inputs = tf.keras.layers.Input(shape=[None, None, 1])
  x = inputs

  # Downsampling through the model
  skips = []
  for down in down_stack:
    x = down(x)
    skips.append(x)

  skips = reversed(skips[:-1])

  # Upsampling and establishing the skip connections
  for up, skip in zip(up_stack, skips):
    x = up(x)
    x = concat([x, skip])

  x = last(x)

  return tf.keras.Model(inputs=inputs, outputs=x)


def discriminator(norm_type='batchnorm', target=True):
  """PatchGan discriminator model (https://arxiv.org/abs/1611.07004).

  Args:
    norm_type: Type of normalization. Either 'batchnorm' or 'instancenorm'.
    target: Bool, indicating whether target image is an input or not.

  Returns:
    Discriminator model
  """

  initializer = tf.random_normal_initializer(0., 0.02)

  inp = tf.keras.layers.Input(shape=[None, None, 1], name='input_image')
  x = inp

  if target:
    tar = tf.keras.layers.Input(shape=[None, None, 1], name='target_image')
    x = tf.keras.layers.concatenate([inp, tar])  # (bs, 64, 64, channels*2)

  down1 = downsample(64, 4, norm_type, False)(x)  # (bs, 32, 32, 256)
  down2 = downsample(128, 4, norm_type)(down1)  # (bs, 16, 16, 512)
  down3 = downsample(256, 4, norm_type)(down2)  # (bs, 8, 8, 1024)

  zero_pad1 = tf.keras.layers.ZeroPadding2D()(down3)  # (bs, 10, 10, 1024)
  conv = tf.keras.layers.Conv2D(
      512, 4, strides=1, kernel_initializer=initializer,
      use_bias=False)(zero_pad1)  # (bs, 7, 7, 1024)

  if norm_type.lower() == 'batchnorm':
    norm1 = tf.keras.layers.BatchNormalization()(conv)
  elif norm_type.lower() == 'instancenorm':
    norm1 = InstanceNormalization()(conv)

  leaky_relu = tf.keras.layers.LeakyReLU()(norm1)

  zero_pad2 = tf.keras.layers.ZeroPadding2D()(leaky_relu)  # (bs, 9, 9, 1024)

  last = tf.keras.layers.Conv2D(
      1, 4, strides=1,
      kernel_initializer=initializer)(zero_pad2)  # (bs, 6, 6, 1)

  if target:
    return tf.keras.Model(inputs=[inp, tar], outputs=last)
  else:
    return tf.keras.Model(inputs=inp, outputs=last)


def get_checkpoint_prefix():
  checkpoint_dir = './training_checkpoints_cycleGAN_patch4'
  checkpoint_prefix = os.path.join(checkpoint_dir, 'ckpt')

  return checkpoint_prefix



class Pix2pix(object):
  """Pix2pix class.

  Args:
    epochs: Number of epochs.
    enable_function: If true, train step is decorated with tf.function.
    buffer_size: Shuffle buffer size..
    batch_size: Batch size.
  """

  def __init__(self, epochs, enable_function):
    self.epochs = epochs
    self.IMG_WIDTH = 256
    self.enable_function = enable_function
    self.lambda_value = 10
    self.lr = 4e-5
    self.loss_object = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    self.generator_g_optimizer = tf.keras.optimizers.Adam(self.lr, beta_1=0.5)
    self.generator_f_optimizer = tf.keras.optimizers.Adam(self.lr, beta_1=0.5)
    self.discriminator_x_optimizer = tf.keras.optimizers.Adam(self.lr, beta_1=0.5)
    self.discriminator_y_optimizer = tf.keras.optimizers.Adam(self.lr, beta_1=0.5)
    self.generator_g = unet_generator(output_channels=1, norm_type='instancenorm')
    self.generator_f = unet_generator(output_channels=1, norm_type='instancenorm')
    self.discriminator_x = discriminator(norm_type='instancenorm', target=False)
    self.discriminator_y = discriminator(norm_type='instancenorm', target=False)
    self.checkpoint = tf.train.Checkpoint(
        generator_g_optimizer=self.generator_g_optimizer,
        generator_f_optimizer=self.generator_f_optimizer,
        discriminator_x_optimizer=self.discriminator_x_optimizer,
        discriminator_y_optimizer=self.discriminator_y_optimizer,
        generator_g=self.generator_g,
        generator_f=self.generator_f,
        discriminator_x=self.discriminator_x,
        discriminator_y=self.discriminator_y)
    self.checkpoint_dir = './training_checkpoints_cycleGAN_patch4'
    self.ckpt_manager = tf.train.CheckpointManager(self.checkpoint,self.checkpoint_dir, max_to_keep=5)
    if self.ckpt_manager.latest_checkpoint:
        self.checkpoint.restore(self.ckpt_manager.latest_checkpoint)
        print ('Latest checkpoint restored!!!')
    else:
        print ('No checkpoint was found')
    

  def discriminator_loss(self, disc_real_output, disc_generated_output):
    real_loss = self.loss_object(
        tf.ones_like(disc_real_output), disc_real_output)

    generated_loss = self.loss_object(tf.zeros_like(
        disc_generated_output), disc_generated_output)

    total_disc_loss = real_loss + generated_loss

    return total_disc_loss * 0.5

  def generator_loss(self, disc_generated_output):
    gan_loss = self.loss_object(tf.ones_like(
        disc_generated_output), disc_generated_output)

    # mean absolute error
    #l1_loss = tf.reduce_mean(tf.abs(target - gen_output))
    #total_gen_loss = gan_loss + (self.lambda_value * l1_loss)
    return gan_loss
  
  def calc_cycle_loss(self, real_image, cycled_image):
      loss1 = tf.reduce_mean(tf.abs(real_image - cycled_image))
      loss2 = ((self.lambda_value) * loss1)
      
      return loss2
  
  def identity_loss(self, real_image, same_image):
      loss_3 = tf.reduce_mean(tf.abs(real_image - same_image))
      loss = loss_3 * 0.5 * self.lambda_value
      
      return loss
  
  def generate_images(self, generator, generator_f, test_input, tar,numepoch):
    prediction=generator(test_input, training=True)
    prediction_MR = generator_f(tar, training=True)
    plt.figure(figsize=(15,15))

    inputimg=tf.reshape(test_input[0],(self.IMG_WIDTH,self.IMG_WIDTH))
    target=tf.reshape(tar[0],(self.IMG_WIDTH,self.IMG_WIDTH))
    predictionimg=tf.reshape(prediction[0],(self.IMG_WIDTH,self.IMG_WIDTH))
    predictionMR = tf.reshape(prediction_MR[0],(self.IMG_WIDTH,self.IMG_WIDTH))

    display_list = [inputimg, target, predictionimg, predictionMR]
    title = ['Input Image', 'Ground Truth', 'Predicted CT', 'Predicted MRI']

    for i in range(4):
        plt.subplot(2, 2, i+1)
        plt.title(title[i])
  # getting the pixel values between [0, 1] to plot it.
        plt.imshow(display_list[i] * 0.5 + 0.5)
        plt.axis('off')
        path_save='./result/predictioncycleGAN_patch4/'
        if not os.path.exists(path_save):
          os.makedirs(path_save)
          print("creating folder for images saving")
          
        fname=str(numepoch)
    plt.savefig(path_save + fname + ".png")
        #plt.show()

  def train_step(self, input_image, target_image, epoch):
    """One train step over the generator and discriminator model.

    Args:
      input_image: Input Image.
      target_image: Target image.

    Returns:
      generator loss, discriminator loss.
    """
    with tf.GradientTape(persistent=True) as gen_tape, tf.GradientTape(persistent=True) as disc_tape:
        #Generator G translates X to Y
        #Generator F translates Y to X
      fake_y = self.generator_g(input_image, training=True)
      cycled_x = self.generator_f (fake_y, training=True)
      
      fake_x = self.generator_f(target_image, training=True)
      cycled_y = self.generator_g(fake_x, training=True)
      
      # same_x and same_y are used for identity loss
      same_x = self.generator_f(input_image)
      same_y = self.generator_g(target_image)
      
      disc_real_x = self.discriminator_x(input_image, training=True)
      disc_real_y = self.discriminator_y(target_image, training=True)
      
      disc_fake_x = self.discriminator_x (fake_x, training=True)
      disc_fake_y = self.discriminator_y (fake_y, training=True)
      
      # calculate the loss
      gen_g_loss = self.generator_loss(disc_fake_y)
      gen_f_loss = self.generator_loss(disc_fake_x)
      
      total_cycle_loss = self.calc_cycle_loss(input_image, cycled_x) + self.calc_cycle_loss(target_image, cycled_y)
      
      #Total generator loss = adversarial loss + cycle loss
      total_gen_g_loss = gen_g_loss + total_cycle_loss + self.identity_loss(target_image, same_y)
      total_gen_f_loss = gen_f_loss + total_cycle_loss + self.identity_loss(input_image, same_x)
      
      disc_x_loss = self.discriminator_loss(disc_real_x, disc_fake_x)
      disc_y_loss = self.discriminator_loss(disc_real_y, disc_fake_y)
      
      
      #Calculate the gradients for generator and discriminator 
      generator_g_gradients = gen_tape.gradient(total_gen_g_loss,
                                              self.generator_g.trainable_variables)
      generator_f_gradients = gen_tape.gradient(total_gen_f_loss,
                                              self.generator_f.trainable_variables)
      discriminator_x_gradients = disc_tape.gradient(disc_x_loss,
                                                     self.discriminator_x.trainable_variables)
      discriminator_y_gradients = disc_tape.gradient(disc_y_loss,
                                                     self.discriminator_y.trainable_variables)

 # Apply the gradients to the optimizer 
      self.generator_g_optimizer.apply_gradients(zip(generator_g_gradients,
                                                     self.generator_g.trainable_variables))
      self.generator_f_optimizer.apply_gradients(zip(generator_f_gradients,
                                                     self.generator_f.trainable_variables))
      self.discriminator_x_optimizer.apply_gradients(zip(discriminator_x_gradients,
                                                         self.discriminator_x.trainable_variables))
      self.discriminator_y_optimizer.apply_gradients(zip(discriminator_y_gradients,
                                                         self.discriminator_y.trainable_variables))
      
      return total_gen_g_loss, total_gen_f_loss, disc_x_loss, disc_y_loss
     
        
  


  def train(self, dataset, checkpoint_pr, testset):
    """Train the GAN for x number of epochs.

    Args:
      dataset: train dataset.
      checkpoint_pr: prefix in which the checkpoints are stored.

    Returns:
      Time for each epoch.
    """
    time_list = []
    if self.enable_function:
      self.train_step = tf.function(self.train_step)

    for epoch in range(self.epochs):
      start_time = time.time()
      for input_image, target_image in dataset:
        #gen_loss, disc_loss = self.train_step(input_image, target_image)
        total_gen_g_loss, total_gen_f_loss, disc_x_loss, disc_y_loss = self.train_step(input_image, target_image, epoch)

      wall_time_sec = time.time() - start_time
      time_list.append(wall_time_sec)
      
      #plot the predicted images
      for example_input, example_target in testset.take(1):
          #print(1)
          self.generate_images(self.generator_g, self.generator_f,example_input, example_target, epoch)
      print('Epoch:',epoch)

      # saving (checkpoint) the model every 50 epochs
      if (epoch + 1) % 20 == 0:
        self.ckpt_manager.save()
        print('checkpoint is bening saved')
        

      template = 'Epoch {}, Generator G loss {}, Generator F loss {}, Discriminator X Loss {}, Discriminator Y Loss {}'
      print (template.format(epoch, total_gen_g_loss, total_gen_f_loss, disc_x_loss, disc_y_loss))
     
    return time_list


def run_main(argv):
  del argv
  kwargs = {'epochs': FLAGS.epochs, 'enable_function': FLAGS.enable_function,
            'path': FLAGS.path, 'buffer_size': FLAGS.buffer_size,
            'batch_size': FLAGS.batch_size}
  main(**kwargs)


def main(epochs, enable_function, path, buffer_size, batch_size):
  path= './data/'
  path_to_folder = path
  #batch_size=2

  pix2pix_object = Pix2pix(epochs, enable_function)

  train_dataset, test_dataset = create_dataset(
      os.path.join(path_to_folder, 'train/*.mat'),
      os.path.join(path_to_folder, 'test/*.mat'),
      buffer_size, batch_size)
  checkpoint_pr = get_checkpoint_prefix()
  #test_dataset = tf.data.Dataset.list_files(path+'test/*.mat')
  #test_dataset = test_dataset.map(load_image_test)
  #test_dataset = test_dataset.batch(batch_size)
  print ('Training ...')
  return pix2pix_object.train(train_dataset, checkpoint_pr,test_dataset)


if __name__ == '__main__':
  app.run(run_main)
